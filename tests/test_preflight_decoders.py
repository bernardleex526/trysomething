"""Tests for Tool 2 read-only CAN motor feedback decoders and mock encoders."""

from __future__ import annotations

import math

from robokit.core.schema import MotorCanConfig
from robokit.preflight.decoders import (
    decode_motor_frames,
    encode_cybergear_feedback,
    encode_damiao_feedback,
    encode_dji_m3508_feedback,
    encode_generic_qdd_feedback,
    encode_odrive_feedback,
    get_motor_decoder,
    list_decoders,
    register_motor_decoder,
)
from robokit.preflight.models import DecodedMotorTelemetry, RawCanFrame


def test_damiao_roundtrip_states_direction_and_zero_offset() -> None:
    motor = MotorCanConfig(
        joint="FR_thigh_joint",
        bus="can0",
        motor_id=6,
        feedback_id=22,
        motor_type="dm_j8009",
        direction=-1,
        zero_offset=0.2,
        torque_limit=45.0,
    )
    # state=0 (disabled before motor enable) MUST NOT be flagged as a fault
    f_disabled = encode_damiao_feedback(
        motor, joint_pos=0.75, vel=-1.2, torque=4.5, temp_mos=34.0, temp_rotor=41.0, state_code=0
    )
    t_dis = decode_motor_frames(motor, [f_disabled])
    assert t_dis.online is True
    assert t_dis.decoder == "damiao"
    assert t_dis.error_code == 0
    assert t_dis.error_label == "disabled"
    assert math.isclose(t_dis.position_rad or 0.0, 0.75, abs_tol=1e-3)
    assert math.isclose(t_dis.velocity_rad_s or 0.0, -1.2, abs_tol=0.05)
    assert math.isclose(t_dis.torque_nm or 0.0, 4.5, abs_tol=0.05)
    assert t_dis.temp_mos_c == 34.0
    assert t_dis.temp_rotor_c == 41.0

    # state=1 (enabled) is also healthy
    f_enabled = encode_damiao_feedback(motor, joint_pos=0.5, state_code=1)
    t_en = decode_motor_frames(motor, [f_enabled])
    assert t_en.error_code == 0
    assert t_en.error_label == "enabled"

    # state=0xA (overcurrent) MUST be flagged as a hardware fault
    f_fault = encode_damiao_feedback(motor, joint_pos=0.5, state_code=0xA)
    t_fault = decode_motor_frames(motor, [f_fault])
    assert t_fault.error_code == 0xA
    assert t_fault.error_label == "overcurrent"


def test_dji_m3508_roundtrip_and_gear_ratio() -> None:
    motor = MotorCanConfig(
        joint="FL_wheel_joint",
        bus="can0",
        motor_id=4,
        feedback_id=20,
        motor_type="hub_m3508",
        direction=-1,
        zero_offset=0.1,
        gear_ratio=2.0,
        torque_limit=18.0,
    )
    frame = encode_dji_m3508_feedback(
        motor, joint_pos=-0.6, vel=3.5, torque=-2.5, temp_rotor=42.0
    )
    tel = decode_motor_frames(motor, [frame])
    assert tel.online is True
    assert tel.decoder == "dji_m3508"
    assert tel.error_code == 0
    assert math.isclose(tel.position_rad or 0.0, -0.6, abs_tol=0.01)
    assert math.isclose(tel.velocity_rad_s or 0.0, 3.5, abs_tol=0.1)
    assert math.isclose(tel.torque_nm or 0.0, -2.5, abs_tol=0.05)
    assert tel.temp_rotor_c == 42.0


def test_cybergear_extended_id_and_fault_bits() -> None:
    motor = MotorCanConfig(
        joint="joint1",
        bus="can0",
        motor_id=3,
        motor_type="cybergear",
        direction=1,
        zero_offset=-0.15,
    )
    f_ok = encode_cybergear_feedback(motor, joint_pos=1.25, vel=0.5, torque=1.5, temp_rotor=37.4)
    assert f_ok.is_extended_id is True
    t_ok = decode_motor_frames(motor, [f_ok])
    assert t_ok.online is True
    assert t_ok.decoder == "cybergear"
    assert t_ok.error_code == 0
    assert math.isclose(t_ok.position_rad or 0.0, 1.25, abs_tol=1e-2)
    assert math.isclose(t_ok.temp_rotor_c or 0.0, 37.4, abs_tol=0.2)

    f_err = encode_cybergear_feedback(motor, joint_pos=0.0, fault_bits=(1 << 1) | (1 << 2))
    t_err = decode_motor_frames(motor, [f_err])
    assert t_err.error_code == 0x06
    assert "overcurrent" in t_err.error_label
    assert "overtemp" in t_err.error_label


def test_odrive_multiframe_aggregation() -> None:
    motor = MotorCanConfig(
        joint="knee",
        bus="can0",
        motor_id=2,
        motor_type="odrive_can",
        direction=-1,
        zero_offset=0.05,
        gear_ratio=5.0,
    )
    frames = encode_odrive_feedback(
        motor,
        joint_pos=-0.8,
        vel=1.2,
        axis_error=0,
        axis_state=1,
        temp_mos=33.5,
        temp_rotor=40.2,
        bus_voltage=47.8,
    )
    tel = decode_motor_frames(motor, frames)
    assert tel.online is True
    assert tel.decoder == "odrive"
    assert tel.frame_count == 4
    assert tel.error_code == 0
    assert math.isclose(tel.position_rad or 0.0, -0.8, abs_tol=1e-4)
    assert math.isclose(tel.velocity_rad_s or 0.0, 1.2, abs_tol=1e-4)
    assert math.isclose(tel.temp_mos_c or 0.0, 33.5, abs_tol=1e-3)
    assert math.isclose(tel.temp_rotor_c or 0.0, 40.2, abs_tol=1e-3)
    assert math.isclose(tel.bus_voltage_v or 0.0, 47.8, abs_tol=1e-3)

    fault_frames = encode_odrive_feedback(motor, joint_pos=0.0, axis_error=0x10)
    tel_f = decode_motor_frames(motor, fault_frames)
    assert tel_f.error_code == 0x10


def test_generic_qdd_and_custom_decoder_registration() -> None:
    motor = MotorCanConfig(
        joint="custom_j", bus="can0", motor_id=9, feedback_id=29, motor_type="generic_qdd"
    )
    frame = encode_generic_qdd_feedback(
        motor, joint_pos=0.456, vel=-0.123, torque=2.34, temp_rotor=44.0, error_code=3
    )
    tel = decode_motor_frames(motor, [frame])
    assert tel.online is True
    assert math.isclose(tel.position_rad or 0.0, 0.456, abs_tol=1e-3)
    assert math.isclose(tel.velocity_rad_s or 0.0, -0.123, abs_tol=1e-3)
    assert math.isclose(tel.torque_nm or 0.0, 2.34, abs_tol=1e-2)
    assert tel.temp_rotor_c == 44.0
    assert tel.error_code == 3

    class CustomDecoder:
        name = "my_custom"

        def matches_frame(self, motor: MotorCanConfig, frame: RawCanFrame) -> bool:
            return frame.arbitration_id == 0x555

        def decode(
            self, motor: MotorCanConfig, frames: list[RawCanFrame]
        ) -> DecodedMotorTelemetry:
            matched = [f for f in frames if self.matches_frame(motor, f)]
            return DecodedMotorTelemetry(
                joint=motor.joint,
                bus=motor.bus,
                motor_id=motor.motor_id,
                motor_type=motor.motor_type,
                decoder=self.name,
                online=bool(matched),
                frame_count=len(matched),
                position_rad=1.23 if matched else None,
            )

    register_motor_decoder("acme_servo", CustomDecoder())
    assert "acme_servo" in list_decoders()
    assert get_motor_decoder("acme_servo").name == "my_custom"
    custom_motor = MotorCanConfig(
        joint="aux", bus="can0", motor_id=1, motor_type="acme_servo"
    )
    custom_tel = decode_motor_frames(
        custom_motor, [RawCanFrame(bus="can0", arbitration_id=0x555, data=b"\x01\x02")]
    )
    assert custom_tel.online is True
    assert custom_tel.position_rad == 1.23


def test_damiao_shared_master_id_and_decoder_params() -> None:
    # Two motors share feedback_id=0x00 (common Damiao default MST_ID).
    m1 = MotorCanConfig(
        joint="j1",
        bus="can0",
        motor_id=1,
        feedback_id=0x00,
        motor_type="dm_j8009",
        torque_limit=30.0,
        decoder_params={"p_max": 12.5, "v_max": 45.0, "t_max": 54.0},
    )
    m2 = MotorCanConfig(
        joint="j2",
        bus="can0",
        motor_id=2,
        feedback_id=0x00,
        motor_type="dm_j8009",
        torque_limit=30.0,
        decoder_params={"p_max": 12.5, "v_max": 45.0, "t_max": 54.0},
    )
    frame_m1 = encode_damiao_feedback(m1, joint_pos=1.0, vel=25.0, torque=40.0, state_code=0)
    t1 = decode_motor_frames(m1, [frame_m1])
    t2 = decode_motor_frames(m2, [frame_m1])
    assert t1.online is True
    assert math.isclose(t1.position_rad or 0.0, 1.0, abs_tol=1e-3)
    assert math.isclose(t1.velocity_rad_s or 0.0, 25.0, abs_tol=0.1)
    assert math.isclose(t1.torque_nm or 0.0, 40.0, abs_tol=0.1)
    assert t2.online is False
    assert t2.frame_count == 0

