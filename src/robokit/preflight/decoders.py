"""Read-only CAN motor feedback decoders and matching mock encoders.

Supported motor families:
- Damiao (``damiao``, ``dm_*`` e.g. ``dm_j8009``, ``dm_j4310``, ``dm_4340``)
- DJI M3508 / C620 (``hub_m3508``, ``dji_m3508``, ``m3508``, ``c620``)
- Xiaomi CyberGear (``cybergear``, ``mi_cybergear``, ``xiaomi``)
- ODrive CANSimple (``odrive``, ``odrive_can``)
- Generic QDD fallback (``generic_qdd``)
"""

from __future__ import annotations

import math
import struct
from typing import Protocol, runtime_checkable

from robokit.core.schema import MotorCanConfig
from robokit.preflight.models import DecodedMotorTelemetry, RawCanFrame

_DAMIAO_POS_MIN, _DAMIAO_POS_MAX = -12.5, 12.5
_DAMIAO_VEL_MIN, _DAMIAO_VEL_MAX = -30.0, 30.0
_DAMIAO_FAULT_LABELS: dict[int, str] = {
    0: "disabled",
    1: "enabled",
    8: "overvoltage",
    9: "undervoltage",
    0xA: "overcurrent",
    0xB: "mos_overtemp",
    0xC: "rotor_overtemp",
    0xD: "comm_lost",
    0xE: "overload",
}

_CYBERGEAR_POS_MIN, _CYBERGEAR_POS_MAX = -4.0 * math.pi, 4.0 * math.pi
_CYBERGEAR_VEL_MIN, _CYBERGEAR_VEL_MAX = -30.0, 30.0
_CYBERGEAR_TORQUE_MIN, _CYBERGEAR_TORQUE_MAX = -12.0, 12.0
_CYBERGEAR_FAULT_BITS: tuple[tuple[int, str], ...] = (
    (1 << 0, "undervoltage"),
    (1 << 1, "overcurrent"),
    (1 << 2, "overtemp"),
    (1 << 3, "magnetic_encoder"),
    (1 << 4, "hall_fault"),
    (1 << 5, "uncalibrated"),
)


def _float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    span = x_max - x_min
    clamped = max(x_min, min(x_max, x))
    return int(round((clamped - x_min) * ((1 << bits) - 1) / span))


def _uint_to_float(x_int: int, x_min: float, x_max: float, bits: int) -> float:
    span = x_max - x_min
    return float(x_int) * span / float((1 << bits) - 1) + x_min


def _wrap_pm_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _expected_std_id(motor: MotorCanConfig) -> int:
    return motor.feedback_id if motor.feedback_id is not None else motor.motor_id


def _motor_pos_from_joint(motor: MotorCanConfig, joint_pos: float) -> float:
    direction = motor.direction if motor.direction in (-1, 1) else 1
    return direction * joint_pos + motor.zero_offset


def _joint_pos_from_motor(motor: MotorCanConfig, motor_pos: float) -> float:
    direction = motor.direction if motor.direction in (-1, 1) else 1
    return direction * (motor_pos - motor.zero_offset)


@runtime_checkable
class MotorDecoder(Protocol):
    """Protocol implemented by read-only CAN motor feedback decoders."""

    name: str

    def matches_frame(self, motor: MotorCanConfig, frame: RawCanFrame) -> bool:
        """Return True if ``frame`` belongs to ``motor``."""
        ...

    def decode(
        self,
        motor: MotorCanConfig,
        frames: list[RawCanFrame],
    ) -> DecodedMotorTelemetry:
        """Decode one or more frames belonging to ``motor`` into telemetry."""
        ...


def _damiao_limits(motor: MotorCanConfig) -> tuple[float, float, float]:
    """Resolve Damiao MIT-mode (p_max, v_max, t_max) scaling ranges."""
    params = motor.decoder_params or {}
    p_max = float(params.get("p_max", _DAMIAO_POS_MAX))
    v_max = float(params.get("v_max", _DAMIAO_VEL_MAX))
    if "t_max" in params:
        t_max = float(params["t_max"])
    else:
        t_max = motor.torque_limit if motor.torque_limit and motor.torque_limit > 0 else 45.0
    return p_max, v_max, t_max


class DamiaoDecoder:
    """Damiao MIT-mode 8-byte feedback decoder (state 0=disabled, 1=enabled, >=8=fault)."""

    name = "damiao"

    def matches_frame(self, motor: MotorCanConfig, frame: RawCanFrame) -> bool:
        return (
            not frame.is_extended_id
            and frame.arbitration_id == _expected_std_id(motor)
            and len(frame.data) == 8
            and (frame.data[0] & 0x0F) == (motor.motor_id & 0x0F)
        )

    def decode(
        self,
        motor: MotorCanConfig,
        frames: list[RawCanFrame],
    ) -> DecodedMotorTelemetry:
        matched = [f for f in frames if self.matches_frame(motor, f)]
        base = DecodedMotorTelemetry(
            joint=motor.joint,
            bus=motor.bus,
            motor_id=motor.motor_id,
            feedback_id=motor.feedback_id,
            motor_type=motor.motor_type,
            decoder=self.name,
            safe_init_window=motor.safe_init_window,
        )
        if not matched:
            return base

        frame = matched[-1]
        data = frame.data
        state_code = (data[0] >> 4) & 0x0F
        q_uint = (data[1] << 8) | data[2]
        dq_uint = (data[3] << 4) | (data[4] >> 4)
        tau_uint = ((data[4] & 0x0F) << 8) | data[5]
        p_max, v_max, t_max = _damiao_limits(motor)

        q_motor = _uint_to_float(q_uint, -p_max, p_max, 16)
        vel_motor = _uint_to_float(dq_uint, -v_max, v_max, 12)
        tau_motor = _uint_to_float(tau_uint, -t_max, t_max, 12)
        direction = motor.direction if motor.direction in (-1, 1) else 1

        # Pre-enable motors normally report state 0 (disabled) or 1 (enabled); only >=8 are faults.
        is_fault = state_code >= 8
        error_code = state_code if is_fault else 0
        error_label = _DAMIAO_FAULT_LABELS.get(
            state_code, f"fault_{state_code:#x}" if is_fault else f"state_{state_code}"
        )

        return base.model_copy(
            update={
                "online": True,
                "frame_count": len(matched),
                "position_rad": _joint_pos_from_motor(motor, q_motor),
                "velocity_rad_s": direction * vel_motor,
                "torque_nm": direction * tau_motor,
                "temp_mos_c": float(data[6]),
                "temp_rotor_c": float(data[7]),
                "error_code": error_code,
                "error_label": error_label,
            }
        )


def encode_damiao_feedback(
    motor: MotorCanConfig,
    joint_pos: float,
    vel: float = 0.0,
    torque: float = 0.0,
    temp_mos: float = 35.0,
    temp_rotor: float = 38.0,
    state_code: int = 0,
    timestamp: float = 0.0,
) -> RawCanFrame:
    """Encode a Damiao MIT 8-byte feedback frame for mock simulation and tests."""
    direction = motor.direction if motor.direction in (-1, 1) else 1
    q_motor = _motor_pos_from_joint(motor, joint_pos)
    vel_motor = direction * vel
    tau_motor = direction * torque
    p_max, v_max, t_max = _damiao_limits(motor)

    q_uint = _float_to_uint(q_motor, -p_max, p_max, 16)
    dq_uint = _float_to_uint(vel_motor, -v_max, v_max, 12)
    tau_uint = _float_to_uint(tau_motor, -t_max, t_max, 12)

    data = bytes(
        [
            ((state_code & 0x0F) << 4) | (motor.motor_id & 0x0F),
            (q_uint >> 8) & 0xFF,
            q_uint & 0xFF,
            (dq_uint >> 4) & 0xFF,
            ((dq_uint & 0x0F) << 4) | ((tau_uint >> 8) & 0x0F),
            tau_uint & 0xFF,
            max(0, min(255, int(round(temp_mos)))),
            max(0, min(255, int(round(temp_rotor)))),
        ]
    )
    return RawCanFrame(
        bus=motor.bus,
        arbitration_id=_expected_std_id(motor),
        data=data,
        is_extended_id=False,
        timestamp=timestamp,
    )


class DjiM3508Decoder:
    """DJI M3508 / C620 ESC 8-byte feedback decoder."""

    name = "dji_m3508"

    def _expected_id(self, motor: MotorCanConfig) -> int:
        if motor.feedback_id is not None:
            return motor.feedback_id
        return 0x200 + motor.motor_id if 1 <= motor.motor_id <= 8 else motor.motor_id

    def matches_frame(self, motor: MotorCanConfig, frame: RawCanFrame) -> bool:
        return (
            not frame.is_extended_id
            and frame.arbitration_id == self._expected_id(motor)
            and len(frame.data) == 8
        )

    def decode(
        self,
        motor: MotorCanConfig,
        frames: list[RawCanFrame],
    ) -> DecodedMotorTelemetry:
        matched = [f for f in frames if self.matches_frame(motor, f)]
        base = DecodedMotorTelemetry(
            joint=motor.joint,
            bus=motor.bus,
            motor_id=motor.motor_id,
            feedback_id=motor.feedback_id,
            motor_type=motor.motor_type,
            decoder=self.name,
            safe_init_window=motor.safe_init_window,
        )
        if not matched:
            return base

        frame = matched[-1]
        angle_raw, rpm, current_raw, temp_c, _reserved = struct.unpack(">HhhBB", frame.data)
        angle_rad = _wrap_pm_pi((angle_raw / 8192.0) * 2.0 * math.pi)
        gear = max(motor.gear_ratio, 1e-6)
        vel_motor = rpm * (2.0 * math.pi / 60.0) / gear
        t_max = motor.torque_limit if motor.torque_limit and motor.torque_limit > 0 else 18.0
        torque_motor = (current_raw / 16384.0) * t_max
        direction = motor.direction if motor.direction in (-1, 1) else 1

        return base.model_copy(
            update={
                "online": True,
                "frame_count": len(matched),
                "position_rad": _joint_pos_from_motor(motor, angle_rad),
                "velocity_rad_s": direction * vel_motor,
                "torque_nm": direction * torque_motor,
                "temp_rotor_c": float(temp_c),
                "error_code": 0,
                "error_label": "ok",
            }
        )


def encode_dji_m3508_feedback(
    motor: MotorCanConfig,
    joint_pos: float,
    vel: float = 0.0,
    torque: float = 0.0,
    temp_rotor: float = 36.0,
    timestamp: float = 0.0,
) -> RawCanFrame:
    """Encode a DJI M3508 / C620 8-byte feedback frame for mock simulation and tests."""
    direction = motor.direction if motor.direction in (-1, 1) else 1
    motor_angle = _motor_pos_from_joint(motor, joint_pos)
    angle_mod = motor_angle % (2.0 * math.pi)
    angle_raw = int(round((angle_mod / (2.0 * math.pi)) * 8192.0)) % 8192
    gear = max(motor.gear_ratio, 1e-6)
    rpm = max(-32768, min(32767, int(round(direction * vel * gear * 60.0 / (2.0 * math.pi)))))
    t_max = motor.torque_limit if motor.torque_limit and motor.torque_limit > 0 else 18.0
    current_raw = max(-16384, min(16384, int(round((direction * torque / t_max) * 16384.0))))
    temp_byte = max(0, min(255, int(round(temp_rotor))))
    arb_id = (
        motor.feedback_id
        if motor.feedback_id is not None
        else (0x200 + motor.motor_id if 1 <= motor.motor_id <= 8 else motor.motor_id)
    )
    data = struct.pack(">HhhBB", angle_raw, rpm, current_raw, temp_byte, 0)
    return RawCanFrame(
        bus=motor.bus,
        arbitration_id=arb_id,
        data=data,
        is_extended_id=False,
        timestamp=timestamp,
    )


class CyberGearDecoder:
    """Xiaomi CyberGear 29-bit extended feedback frame decoder (comm type 2)."""

    name = "cybergear"

    def matches_frame(self, motor: MotorCanConfig, frame: RawCanFrame) -> bool:
        if not frame.is_extended_id or len(frame.data) != 8:
            return False
        comm_type = (frame.arbitration_id >> 24) & 0x1F
        src_motor_id = (frame.arbitration_id >> 8) & 0xFF
        return comm_type == 2 and src_motor_id == (motor.motor_id & 0xFF)

    def decode(
        self,
        motor: MotorCanConfig,
        frames: list[RawCanFrame],
    ) -> DecodedMotorTelemetry:
        matched = [f for f in frames if self.matches_frame(motor, f)]
        base = DecodedMotorTelemetry(
            joint=motor.joint,
            bus=motor.bus,
            motor_id=motor.motor_id,
            feedback_id=motor.feedback_id,
            motor_type=motor.motor_type,
            decoder=self.name,
            safe_init_window=motor.safe_init_window,
        )
        if not matched:
            return base

        frame = matched[-1]
        fault_bits = (frame.arbitration_id >> 16) & 0x3F
        angle_raw, vel_raw, torque_raw, temp_raw = struct.unpack(">HHHH", frame.data)
        angle_motor = _uint_to_float(angle_raw, _CYBERGEAR_POS_MIN, _CYBERGEAR_POS_MAX, 16)
        vel_motor = _uint_to_float(vel_raw, _CYBERGEAR_VEL_MIN, _CYBERGEAR_VEL_MAX, 16)
        torque_motor = _uint_to_float(
            torque_raw, _CYBERGEAR_TORQUE_MIN, _CYBERGEAR_TORQUE_MAX, 16
        )
        direction = motor.direction if motor.direction in (-1, 1) else 1

        labels = [name for bit, name in _CYBERGEAR_FAULT_BITS if fault_bits & bit]
        error_label = ",".join(labels) if labels else "ok"

        return base.model_copy(
            update={
                "online": True,
                "frame_count": len(matched),
                "position_rad": _joint_pos_from_motor(motor, angle_motor),
                "velocity_rad_s": direction * vel_motor,
                "torque_nm": direction * torque_motor,
                "temp_rotor_c": float(temp_raw) / 10.0,
                "error_code": fault_bits,
                "error_label": error_label,
            }
        )


def encode_cybergear_feedback(
    motor: MotorCanConfig,
    joint_pos: float,
    vel: float = 0.0,
    torque: float = 0.0,
    temp_rotor: float = 36.0,
    fault_bits: int = 0,
    host_id: int = 0xFD,
    mode_state: int = 0,
    timestamp: float = 0.0,
) -> RawCanFrame:
    """Encode a Xiaomi CyberGear 29-bit extended feedback frame."""
    direction = motor.direction if motor.direction in (-1, 1) else 1
    arb_id = (
        (2 << 24)
        | ((mode_state & 0x03) << 22)
        | ((fault_bits & 0x3F) << 16)
        | ((motor.motor_id & 0xFF) << 8)
        | (host_id & 0xFF)
    )
    angle_raw = _float_to_uint(
        _motor_pos_from_joint(motor, joint_pos),
        _CYBERGEAR_POS_MIN,
        _CYBERGEAR_POS_MAX,
        16,
    )
    vel_raw = _float_to_uint(direction * vel, _CYBERGEAR_VEL_MIN, _CYBERGEAR_VEL_MAX, 16)
    torque_raw = _float_to_uint(
        direction * torque, _CYBERGEAR_TORQUE_MIN, _CYBERGEAR_TORQUE_MAX, 16
    )
    temp_raw = max(0, min(65535, int(round(temp_rotor * 10.0))))
    data = struct.pack(">HHHH", angle_raw, vel_raw, torque_raw, temp_raw)
    return RawCanFrame(
        bus=motor.bus,
        arbitration_id=arb_id,
        data=data,
        is_extended_id=True,
        timestamp=timestamp,
    )


class ODriveDecoder:
    """ODrive CANSimple multi-frame decoder (heartbeat/encoder/temperature/vbus)."""

    name = "odrive"

    def matches_frame(self, motor: MotorCanConfig, frame: RawCanFrame) -> bool:
        if frame.is_extended_id:
            return False
        node_id = frame.arbitration_id >> 5
        cmd_id = frame.arbitration_id & 0x1F
        return node_id == motor.motor_id and cmd_id in (0x01, 0x09, 0x15, 0x17)

    def decode(
        self,
        motor: MotorCanConfig,
        frames: list[RawCanFrame],
    ) -> DecodedMotorTelemetry:
        matched = [f for f in frames if self.matches_frame(motor, f)]
        base = DecodedMotorTelemetry(
            joint=motor.joint,
            bus=motor.bus,
            motor_id=motor.motor_id,
            feedback_id=motor.feedback_id,
            motor_type=motor.motor_type,
            decoder=self.name,
            safe_init_window=motor.safe_init_window,
        )
        if not matched:
            return base

        direction = motor.direction if motor.direction in (-1, 1) else 1
        gear = max(motor.gear_ratio, 1e-6)
        updates: dict[str, object] = {"online": True, "frame_count": len(matched)}

        for frame in matched:
            cmd_id = frame.arbitration_id & 0x1F
            if cmd_id == 0x01 and len(frame.data) >= 5:
                axis_error, axis_state = struct.unpack_from("<IB", frame.data, 0)
                updates["error_code"] = int(axis_error)
                updates["error_label"] = (
                    f"axis_error_{axis_error:#x}" if axis_error else f"axis_state_{axis_state}"
                )
            elif cmd_id == 0x09 and len(frame.data) >= 8:
                pos_rev, vel_rev_s = struct.unpack_from("<ff", frame.data, 0)
                pos_rad = pos_rev * 2.0 * math.pi / gear
                vel_rad_s = vel_rev_s * 2.0 * math.pi / gear
                updates["position_rad"] = _joint_pos_from_motor(motor, pos_rad)
                updates["velocity_rad_s"] = direction * vel_rad_s
            elif cmd_id == 0x15 and len(frame.data) >= 8:
                temp_fet, temp_motor = struct.unpack_from("<ff", frame.data, 0)
                updates["temp_mos_c"] = float(temp_fet)
                updates["temp_rotor_c"] = float(temp_motor)
            elif cmd_id == 0x17 and len(frame.data) >= 8:
                bus_voltage, _bus_current = struct.unpack_from("<ff", frame.data, 0)
                updates["bus_voltage_v"] = float(bus_voltage)

        return base.model_copy(update=updates)


def encode_odrive_feedback(
    motor: MotorCanConfig,
    joint_pos: float,
    vel: float = 0.0,
    axis_error: int = 0,
    axis_state: int = 1,
    temp_mos: float = 34.0,
    temp_rotor: float = 39.0,
    bus_voltage: float = 48.0,
    bus_current: float = 0.2,
    timestamp: float = 0.0,
) -> list[RawCanFrame]:
    """Encode ODrive CANSimple heartbeat, encoder, temperature, and voltage frames."""
    direction = motor.direction if motor.direction in (-1, 1) else 1
    gear = max(motor.gear_ratio, 1e-6)
    node = motor.motor_id << 5
    pos_rev = (_motor_pos_from_joint(motor, joint_pos) * gear) / (2.0 * math.pi)
    vel_rev_s = (direction * vel * gear) / (2.0 * math.pi)

    return [
        RawCanFrame(
            bus=motor.bus,
            arbitration_id=node | 0x01,
            data=struct.pack("<IBBBB", axis_error, axis_state, 0, 0, 0),
            timestamp=timestamp,
        ),
        RawCanFrame(
            bus=motor.bus,
            arbitration_id=node | 0x09,
            data=struct.pack("<ff", pos_rev, vel_rev_s),
            timestamp=timestamp,
        ),
        RawCanFrame(
            bus=motor.bus,
            arbitration_id=node | 0x15,
            data=struct.pack("<ff", temp_mos, temp_rotor),
            timestamp=timestamp,
        ),
        RawCanFrame(
            bus=motor.bus,
            arbitration_id=node | 0x17,
            data=struct.pack("<ff", bus_voltage, bus_current),
            timestamp=timestamp,
        ),
    ]


class GenericQddDecoder:
    """Default fallback decoder for ``generic_qdd`` or custom motor types."""

    name = "generic_qdd"

    def matches_frame(self, motor: MotorCanConfig, frame: RawCanFrame) -> bool:
        return frame.arbitration_id == _expected_std_id(motor)

    def decode(
        self,
        motor: MotorCanConfig,
        frames: list[RawCanFrame],
    ) -> DecodedMotorTelemetry:
        matched = [f for f in frames if self.matches_frame(motor, f)]
        base = DecodedMotorTelemetry(
            joint=motor.joint,
            bus=motor.bus,
            motor_id=motor.motor_id,
            feedback_id=motor.feedback_id,
            motor_type=motor.motor_type,
            decoder=self.name,
            safe_init_window=motor.safe_init_window,
        )
        if not matched:
            return base

        frame = matched[-1]
        if len(frame.data) == 8:
            pos_mrad, vel_mrad_s, torque_cnm, temp_c, error_code = struct.unpack(
                ">hhhBB", frame.data
            )
            direction = motor.direction if motor.direction in (-1, 1) else 1
            return base.model_copy(
                update={
                    "online": True,
                    "frame_count": len(matched),
                    "position_rad": _joint_pos_from_motor(motor, pos_mrad / 1000.0),
                    "velocity_rad_s": direction * (vel_mrad_s / 1000.0),
                    "torque_nm": direction * (torque_cnm / 100.0),
                    "temp_rotor_c": float(temp_c),
                    "error_code": int(error_code),
                    "error_label": f"fault_{error_code}" if error_code else "ok",
                }
            )

        return base.model_copy(update={"online": True, "frame_count": len(matched)})


def encode_generic_qdd_feedback(
    motor: MotorCanConfig,
    joint_pos: float,
    vel: float = 0.0,
    torque: float = 0.0,
    temp_rotor: float = 35.0,
    error_code: int = 0,
    timestamp: float = 0.0,
) -> RawCanFrame:
    """Encode a generic QDD 8-byte feedback frame for mock simulation and tests."""
    direction = motor.direction if motor.direction in (-1, 1) else 1
    pos_mrad = max(-32768, min(32767, int(round(_motor_pos_from_joint(motor, joint_pos) * 1000.0))))
    vel_mrad_s = max(-32768, min(32767, int(round(direction * vel * 1000.0))))
    torque_cnm = max(-32768, min(32767, int(round(direction * torque * 100.0))))
    data = struct.pack(
        ">hhhBB",
        pos_mrad,
        vel_mrad_s,
        torque_cnm,
        max(0, min(255, int(round(temp_rotor)))),
        max(0, min(255, int(error_code))),
    )
    return RawCanFrame(
        bus=motor.bus,
        arbitration_id=_expected_std_id(motor),
        data=data,
        is_extended_id=False,
        timestamp=timestamp,
    )


_DECODERS: dict[str, MotorDecoder] = {}


def register_motor_decoder(name: str, decoder: MotorDecoder) -> None:
    """Register or replace a motor feedback decoder by name."""
    _DECODERS[name.strip().lower()] = decoder


def list_decoders() -> list[str]:
    """Return sorted names of registered motor feedback decoders."""
    return sorted(_DECODERS.keys())


def get_motor_decoder(motor_type: str) -> MotorDecoder:
    """Resolve the decoder instance matching ``motor_type``."""
    key = (motor_type or "generic_qdd").strip().lower()
    if key in _DECODERS:
        return _DECODERS[key]
    if key.startswith("dm_") or "damiao" in key:
        return _DECODERS["damiao"]
    if key in ("hub_m3508", "dji_m3508", "m3508", "c620") or "m3508" in key:
        return _DECODERS["dji_m3508"]
    if key in ("cybergear", "mi_cybergear", "xiaomi") or "cybergear" in key:
        return _DECODERS["cybergear"]
    if key in ("odrive", "odrive_can") or key.startswith("odrive"):
        return _DECODERS["odrive"]
    return _DECODERS["generic_qdd"]


def decode_motor_frames(
    motor: MotorCanConfig,
    frames: list[RawCanFrame],
) -> DecodedMotorTelemetry:
    """Decode all frames for a single motor using the matched decoder."""
    decoder = get_motor_decoder(motor.motor_type)
    return decoder.decode(motor, frames)


def encode_mock_motor_frames(
    motor: MotorCanConfig,
    joint_pos: float,
    *,
    vel: float = 0.0,
    torque: float = 0.0,
    temp_mos: float = 35.0,
    temp_rotor: float = 38.0,
    bus_voltage: float = 48.0,
    fault: bool = False,
    timestamp: float = 0.0,
) -> list[RawCanFrame]:
    """Encode realistic binary CAN frame(s) for ``motor`` according to its decoder."""
    decoder_name = get_motor_decoder(motor.motor_type).name
    if decoder_name == "damiao":
        return [
            encode_damiao_feedback(
                motor,
                joint_pos,
                vel=vel,
                torque=torque,
                temp_mos=temp_mos,
                temp_rotor=temp_rotor,
                state_code=0xA if fault else 0,
                timestamp=timestamp,
            )
        ]
    if decoder_name == "dji_m3508":
        return [
            encode_dji_m3508_feedback(
                motor,
                joint_pos,
                vel=vel,
                torque=torque,
                temp_rotor=temp_rotor,
                timestamp=timestamp,
            )
        ]
    if decoder_name == "cybergear":
        return [
            encode_cybergear_feedback(
                motor,
                joint_pos,
                vel=vel,
                torque=torque,
                temp_rotor=temp_rotor,
                fault_bits=0x02 if fault else 0,
                timestamp=timestamp,
            )
        ]
    if decoder_name == "odrive":
        return encode_odrive_feedback(
            motor,
            joint_pos,
            vel=vel,
            axis_error=0x01 if fault else 0,
            temp_mos=temp_mos,
            temp_rotor=temp_rotor,
            bus_voltage=bus_voltage,
            timestamp=timestamp,
        )
    return [
        encode_generic_qdd_feedback(
            motor,
            joint_pos,
            vel=vel,
            torque=torque,
            temp_rotor=temp_rotor,
            error_code=1 if fault else 0,
            timestamp=timestamp,
        )
    ]


register_motor_decoder("damiao", DamiaoDecoder())
register_motor_decoder("dji_m3508", DjiM3508Decoder())
register_motor_decoder("cybergear", CyberGearDecoder())
register_motor_decoder("odrive", ODriveDecoder())
register_motor_decoder("generic_qdd", GenericQddDecoder())


__all__ = [
    "CyberGearDecoder",
    "DamiaoDecoder",
    "DjiM3508Decoder",
    "GenericQddDecoder",
    "MotorDecoder",
    "ODriveDecoder",
    "decode_motor_frames",
    "encode_cybergear_feedback",
    "encode_damiao_feedback",
    "encode_dji_m3508_feedback",
    "encode_generic_qdd_feedback",
    "encode_mock_motor_frames",
    "encode_odrive_feedback",
    "get_motor_decoder",
    "list_decoders",
    "register_motor_decoder",
]
