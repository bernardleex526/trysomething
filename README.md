# robokit (`rk`)

面向轮足四足、人形、机械臂等机器人的 **URDF / MJCF 诊断、Sim2Real 一致性审计与离线 Web 3D Studio 工具箱**。

- **纯 Python >= 3.10**，核心无 `rclpy` / `python-can` 强依赖，既可在 **ROS 2 Jazzy (Ubuntu 24.04)** 开发机使用，也可直接部署到 **ROS 2 Humble (Ubuntu 22.04)** 实机板端。
- **零 ROS 环境变量可运行**：`package://` 资源路径自动按「显式 `--pkg-path` -> `AMENT_PREFIX_PATH` / `ROS_PACKAGE_PATH` -> 向上扫描 `package.xml` -> 相对路径」逐级解析。
- **100% 离线 3D Studio**：内置 vendored Three.js 与全部 loader 依赖，无需外网 / CDN 即可在本地浏览器交互检查模型、碰撞体、CoM 与 Sim2Real 问题。
- **共享配置 `robot_profile.yaml`**：将模型路径、RL 配置、SocketCAN 映射、对称性规则及未来 Tool 2 真机 `preflight` 预检配置统一收口。

---

## 目录结构

```text
.
├── src/robokit/
│   ├── core/        # Pydantic v2 Schema、3D 运动学/惯量分析、资源解析、Profile 管理
│   ├── parsers/     # URDF/xacro、MJCF、RL Policy (自适应别名/正则)、CAN Mapping 解析器
│   ├── checks/      # urdf check (doctor) 与 sim2real audit 规则引擎
│   ├── exporters/   # C++ Header / Python / Isaac Lab / MuJoCo / YAML Pose 代码导出
│   ├── studio/      # FastAPI 后端 + 100% 离线 Three.js Web 3D Studio
│   ├── preflight/   # Tool 2 真机/USB-CAN 只读预检、电机解码、Mock 演练与快照打包
│   └── cli.py       # Click + Rich CLI (robokit / rk)
├── examples/
│   ├── wheel_legged_dog/   # 16-DOF 轮足四足示例（含 STL、MJCF、RL、2 路 CAN 及乱序 RL 配置）
│   └── arm_6dof/           # 6-DOF 机械臂示例（含末端夹爪 STL、MJCF、RL、单路 CAN）
└── tests/                  # pytest 单元测试、CLI 与离线 Playwright 端到端测试
```

---

## 安装

建议使用 Python 3.10+ 虚拟环境：

```bash
# 基础安装（包含 CLI 与离线 Web 3D Studio）
pip install -e .

# 开发与测试依赖（pytest、httpx）
pip install -e ".[dev]"

# 可选：为未来 Tool 2 真机 CAN preflight 插件预留 python-can
pip install -e ".[preflight]"
```

安装完成后可直接使用 `rk` 或 `robokit` 命令（两者等价）。

---

## CLI 快速上手

内置两个开箱即用的完整示例机器人（均可通过全部校验且 **0 errors / 0 warnings**）：

- `examples/wheel_legged_dog/`：16-DOF 轮足四足（`base_link` + `imu_link` + `lidar_link` + 4 条腿 × `hip/thigh/calf/wheel`，双路 SocketCAN `can0`/`can1` 共 16 电机）
- `examples/arm_6dof/`：6-DOF 机械臂（`base_link` + `link1..link6` + `tool0` + `camera_link`，单路 `can0` 共 6 电机）

### 1. 生成共享配置文件 `rk profile init`

```bash
rk profile init examples/wheel_legged_dog/urdf/wheel_legged_dog.urdf \
  -o /tmp/wheel_legged_dog_profile.yaml \
  --morphology wheel_legged

# 如 URDF 所在目录外有 ROS 包，可重复传入 --pkg-path
rk profile init path/to/robot.urdf --pkg-path my_robot=/path/to/my_robot
```

### 2. URDF / xacro / MJCF 健康诊断 `rk urdf check`

支持传入 `robot_profile.yaml` 或直接传入 `.urdf` / `.xacro` / `.xml`：

```bash
# 轮足四足（0 errors, 0 warnings）
rk urdf check examples/wheel_legged_dog/robot_profile.yaml

# 6-DOF 机械臂（0 errors, 0 warnings）
rk urdf check examples/arm_6dof/robot_profile.yaml

# CI 严格模式（出现 warn 也返回退出码 1）
rk urdf check examples/wheel_legged_dog/robot_profile.yaml --strict

# 输出纯 JSON（无 Rich/ANSI 控制符，便于脚本与 CI 消费）
rk urdf check examples/wheel_legged_dog/robot_profile.yaml --json | python3 -m json.tool
```

主要检查规则：`INERTIA_MISSING`、`INERTIA_NON_POSITIVE_DEFINITE`、`INERTIA_TRIANGLE_INEQUALITY`、`MASS_ZERO_OR_NEGATIVE`、`WHEEL_NOT_CONTINUOUS`、`SYMMETRY_MASS_MISMATCH`、`SYMMETRY_COM_MISMATCH`、`SYMMETRY_JOINT_MISMATCH`、`COLLISION_MISSING`、`VISUAL_MISSING`、`MESH_NOT_FOUND`、`LIMIT_INVALID`、`DYNAMICS_NEGATIVE`、`TREE_DISCONNECTED`。

### 3. 跨源 Sim2Real 一致性审计 `rk sim2real audit`

对齐并审计 **URDF / MJCF / RL Policy Config / CAN Mapping** 四个来源：

```bash
# 轮足四足完整审计（通过，0 errors / 0 warnings）
rk sim2real audit --profile examples/wheel_legged_dog/robot_profile.yaml

# 6-DOF 机械臂完整审计（通过，0 errors / 0 warnings）
rk sim2real audit --profile examples/arm_6dof/robot_profile.yaml

# 示例：使用按关节功能分组重排的 RL 配置（legged_gym 风格别名 + 正则键）
# 会触发 JOINT_ORDER_MISMATCH 警告并生成精确 index_maps（urdf_to_rl / rl_to_urdf）
rk sim2real audit \
  --profile examples/wheel_legged_dog/robot_profile.yaml \
  --rl examples/wheel_legged_dog/configs/rl_policy_reordered.yaml

# 也可脱离 profile 直接组合参数并输出 JSON
rk sim2real audit \
  --urdf examples/wheel_legged_dog/urdf/wheel_legged_dog.urdf \
  --mjcf examples/wheel_legged_dog/mjcf/wheel_legged_dog.xml \
  --rl examples/wheel_legged_dog/configs/rl_policy.yaml \
  --can examples/wheel_legged_dog/configs/can_mapping.yaml \
  --json
```

> `index_maps` 遵循 `dst[i] = src[src_to_dst[i]]`（若目标关节在源中缺失则为 `-1`）。例如将 URDF 顺序向量重排到 RL 顺序：`rl_vec = [urdf_vec[idx] for idx in index_maps["urdf_to_rl"]]`。

主要检查规则：`JOINT_MISSING_IN_SOURCE`、`JOINT_ORDER_MISMATCH`、`JOINT_TYPE_MISMATCH`、`JOINT_AXIS_OR_SIGN_CONFLICT`、`DEFAULT_POS_OUT_OF_LIMITS`、`DEFAULT_POS_LOW_MARGIN`、`LIMIT_MISMATCH_URDF_MJCF`、`EFFORT_LIMIT_EXCEEDED`、`PD_GAIN_INVALID`、`CAN_BUS_UNDEFINED`、`CAN_ID_COLLISION`、`SAFE_INIT_WINDOW_INVALID`。

### 4. 部署代码与姿态导出 `rk sim2real export`

支持 `--format` 取值：`cpp` | `python` | `isaac` | `mujoco` | `yaml`：

```bash
# 导出 C++ 头文件（包含关节数、名称数组、index_maps、kp/kd、action_scale、CAN ID/方向表）
rk sim2real export --profile examples/wheel_legged_dog/robot_profile.yaml \
  --format cpp --pose stand -o /tmp/wheel_legged_dog_config.hpp

# 导出 Isaac Lab 配置片段（配合重排 RL 配置观察 index_maps）
rk sim2real export \
  --profile examples/wheel_legged_dog/robot_profile.yaml \
  --rl examples/wheel_legged_dog/configs/rl_policy_reordered.yaml \
  --format isaac

# 导出其他格式
rk sim2real export --profile examples/arm_6dof/robot_profile.yaml --format python --pose home
rk sim2real export --profile examples/arm_6dof/robot_profile.yaml --format mujoco --pose home
rk sim2real export --profile examples/arm_6dof/robot_profile.yaml --format yaml --pose ready
```

### 5. 启动离线 Web 3D Studio `rk studio`

```bash
# 从共享 profile 启动（自动加载 URDF、MJCF、RL、CAN 与审计报告）
rk studio examples/wheel_legged_dog/robot_profile.yaml --port 8765

# 无桌面 / 远程环境可加 --no-browser
rk studio examples/arm_6dof/robot_profile.yaml --host 127.0.0.1 --port 8765 --no-browser

# 也可直接传入 URDF 并临时叠加其它源文件
rk studio examples/wheel_legged_dog/urdf/wheel_legged_dog.urdf \
  --mjcf examples/wheel_legged_dog/mjcf/wheel_legged_dog.xml \
  --rl examples/wheel_legged_dog/configs/rl_policy.yaml \
  --can examples/wheel_legged_dog/configs/can_mapping.yaml
```

### 6. Tool 2 真机 / USB-CAN 上电前一键巡检 `rk preflight`

默认采用 **只读诊断模式**（不发送 CAN 控制帧），按 **L1 SocketCAN 与电机反馈 → L2 ROS 2 话题/TF/IMU → L3 板载系统与时钟同步** 分层体检，并给出诊断结果与退出码：

- `PASS`（退出码 `0`）：所选诊断项未产生错误或告警，不代表可以使能电机
- `WARN`（默认退出码 `0`，`--strict` 下 `1`）：存在告警，需确认
- `BLOCK`（退出码 `2`）：存在严重诊断问题，**不得据此使能电机**
- `INCOMPLETE`（退出码 `3`）：未选择任何内置诊断层，不能作为通过结果

报告及快照 manifest 同时提供 `mode`（live/mock）、`layers_run`、`coverage`（none/partial/full，指三个内置层的选择覆盖率）和 `evidence_scope`：
`INCOMPLETE`（空检查）、`REHEARSAL`（离线模拟，可同时是部分覆盖）、`PARTIAL`（部分真实诊断）、`LIVE_DIAGNOSTICS`（三个层均选择的只读诊断）。
`passed` 为兼容 CI 的诊断结果字段（PASS/WARN 为 true；BLOCK/INCOMPLETE 为 false），不等于使能授权；
`motor_enable_authorized` 始终为 false。即使实机全层 PASS，也仅表示所选诊断项通过，必须按独立的硬件安全流程决定是否使能，不得将退出码、PASS 或截图当作使能许可。

```bash
# 仅预览配置的检查项（不探测硬件）
rk preflight --plan --profile examples/wheel_legged_dog/robot_profile.yaml

# 无真机 / 无 ROS 2 离线演练（合成真实二进制 CAN 帧并通过完整解码器与规则链）
rk preflight --mock --profile examples/wheel_legged_dog/robot_profile.yaml
rk preflight --mock --profile examples/arm_6dof/robot_profile.yaml

# 查看所有内置故障演练场景
rk preflight --list-scenarios

# 注入故障演练（--fault-scenario 自动启用 --mock）
rk preflight --fault-scenario motor_offline --profile examples/wheel_legged_dog/robot_profile.yaml
rk preflight --fault-scenario multi_fault --profile examples/wheel_legged_dog/robot_profile.yaml --json

# 仅跑部分层级（如现场只查 CAN + 系统）并打包离线诊断快照
rk preflight --profile examples/wheel_legged_dog/robot_profile.yaml \
  --layers can,system --snapshot /tmp/preflight_snapshot.tar.gz

# 或输出目录快照（含 manifest.json、preflight_report.json、profile/ 与 git diff）
rk preflight --mock --fault-scenario warn_only \
  --profile examples/wheel_legged_dog/robot_profile.yaml --strict \
  --snapshot /tmp/preflight_snap_dir
```

内置只读电机反馈解码器（可通过 `robokit.preflight.register_motor_decoder` 扩展）：`damiao`（达妙 `dm_*` MIT 8 字节帧，`state=0/1` 正常、`>=8` 报硬件故障）、`dji_m3508`（大疆 `hub_m3508`/`m3508`/`c620`）、`cybergear`（小米 29 位扩展帧）、`odrive`（CANSimple 多帧心跳/编码器/温度/电压）、`generic_qdd`。

> `rclpy` 与 `python-can` 仅在实机模式下按需懒加载；未安装 `python-can` 时 Linux 会自动回退到标准库 `socket.AF_CAN` 只读抓帧，未安装 `psutil` 时直接读取 `/proc` 与 `/sys`。

---

## 离线 Web 3D Studio 功能概览

启动后浏览器访问 `http://127.0.0.1:8765`，全量 Three.js（r170+、`three.core.min.js`、`OrbitControls`、`STLLoader`/`OBJLoader`/`ColladaLoader`）均本地托管在 `/static/vendor/three/` 下，**零外部网络请求**。

- **三栏工程师布局（深色主题，Z-up 坐标系）**
  - **左栏**：Link/Joint 结构树（支持过滤与 3D 高亮定位）、`Doctor` 报告标签页（模块质量统计 + 问题点击高亮）、`Sim2Real` 报告标签页（问题列表 + 跨源索引对齐表）。
  - **中栏**：全高 3D 视口，顶部显示总质量、CoM XYZ、`ground_z` 与选中对象；右上支持 `Iso` / `Front` / `Side` / `Top` / `Reset` 视角快捷键；底部提供显示切换：
    - `Visual`（视觉模型）
    - `Collision`（碰撞体）
    - `Collision Overlay`（半透明叠加对比视觉/碰撞包络）
    - `TF Axes`（各 Link RGB=XYZ 坐标系）
    - `Joint Axes`（可动关节轴向箭头）
    - `CoM & Projection`（质心球、铅垂虚线与地面投影环）
    - `Wheel Spin`（持续旋转 `wheel_joints` / `continuous` 轮子验证轴向与轮毂朝向）
  - **右栏**：
    - `Pose Presets`（自动汇总 `zero`、Profile 预设如 `stand`/`crouch`/`home`/`ready`，以及 `lower_limit`/`upper_limit`）
    - 分组关节滑块（数值输入、限位范围、贴近/到达限位变色预警，实时联动 `POST /api/kinematics`）
    - `Forward Kinematics` 末端位姿实时表（可勾选末端 Link，显示 XYZ、RPY deg、Quat xyzw）
    - `L/R Symmetry Delta` 左右镜像偏差表（`norm` 与 `dx/dy/dz`）
- **Export / Copy 弹窗**：一键将当前调好的关节姿态导出为 `YAML`、`C++`、`Python`、`Isaac Lab`、`MuJoCo` 代码并复制。
- **安全文件访问**：后端仅通过启动时生成的白名单 `mesh_id`（`/api/meshes/{mesh_id}`）提供已解析的 Mesh 文件，杜绝路径穿越。

---

## `robot_profile.yaml` 配置概览

```yaml
schema_version: "1.0"
name: wheel_legged_dog
morphology: wheel_legged        # wheel_legged | quadruped | wheeled_humanoid | arm | mobile_manipulator | custom
base_link: base_link
urdf: urdf/wheel_legged_dog.urdf
mjcf: mjcf/wheel_legged_dog.xml
rl_config: configs/rl_policy.yaml
can_mapping: configs/can_mapping.yaml   # 可选；profile 内联 can_buses/motors 为空时自动加载
package_paths: {}                       # 可选；显式包名到路径映射
rl_field_map: {}                        # 可选；自定义 RL YAML 字段映射

wheel_joints: [FL_wheel_joint, FR_wheel_joint, RL_wheel_joint, RR_wheel_joint]
module_groups:
  base: [base_link]
  sensors: [imu_link, lidar_link]
  legs: [...]
  wheels: [...]

symmetry_pairs:
  - left: FL_thigh_link
    right: FR_thigh_link
    mirror_axis: y                      # x | y | z

end_effectors: [FL_wheel_link, FR_wheel_link, RL_wheel_link, RR_wheel_link]

poses:
  zero: { ... }
  stand: { ... }
  crouch: { ... }

rules:                                  # 覆盖任意 Doctor / Sim2Real 规则
  SYMMETRY_MASS_MISMATCH:
    severity: warn                      # error | warn | ignore
    threshold: 0.02
  SYMMETRY_COM_MISMATCH:
    severity: warn
    threshold: 0.005

preflight:                              # Tool 2 真机预检配置（预留）
  ros_distro_hint: auto
  expected_topics:
    - topic: /joint_states
      msg_type: sensor_msgs/msg/JointState
      min_hz: 100.0
      max_jitter_ms: 5.0
      required: true
  required_tf_chains:
    - [odom, base_link]
    - [base_link, imu_link]
  imu_topic: /imu/data
  imu_gravity_tol: 0.5
```

独立的 `configs/can_mapping.yaml` 使用与 `robot_profile.yaml` 完全一致的 `can_buses` 和 `motors` 结构：

- `can_buses`: `{interface, bustype, bitrate, description}`
- `motors`: `{joint, bus, motor_id, feedback_id, motor_type, direction, zero_offset, gear_ratio, torque_limit, temp_warn_c, temp_max_c, safe_init_window}`

### USB-CAN 与 Tool 2 Preflight 路线图

- **已就绪（Tool 1）**：`can_buses` / `motors` 静态配置审计（总线未定义、ID/反馈 ID 冲突、力矩超限、方向符号非法、上电 `safe_init_window` 安全窗口检查）、`rk preflight` 配置预览、以及 `robokit.preflight.PreflightPlugin` / `PreflightResult` 插件契约。
- **规划中（Tool 2）**：
  - Linux SocketCAN / USB-CAN 在线扫描（总线 `UP` 状态、比特率核验、电机响应 Ping 与固件/温度采样）
  - 实机安全上电检查（确认当前编码器位置落入 `safe_init_window`、核对 `direction` / `zero_offset`）
  - ROS 2 运行时预检插件（按需懒加载 `rclpy`，校验 `/joint_states`、`/imu/data` 等话题频率与抖动、TF 链路连通性及静止 IMU 重力方向误差）

---

## 运行测试

```bash
pytest -v
```

测试覆盖 `math3d`/FK、URDF/MJCF/RL/CAN 解析器、全部 Doctor 与 Sim2Real 规则（含故障注入与规则覆写）、5 种代码导出格式、CLI 命令退出码与 JSON 输出、FastAPI Studio 接口安全及离线无头 Chromium（Playwright + SwiftShader）交互验证。
