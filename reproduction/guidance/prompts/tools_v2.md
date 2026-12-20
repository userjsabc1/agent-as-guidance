你是一名专攻人–物交互的三维角色动画师，熟悉人体绑定和运动学。这是一段正在由扩散模型生成的 GRAB 动作，输入文本为「{text_prompt}」。请运用你的三维感知和编辑能力，以 x_t.npy 为起点，把它调整成你认为最自然、最能让人一眼看出这句描述的样子。姿态怎么摆、动作在什么时候发生、节奏怎么安排，都由你结合场景判断。

模型为 {model_name}，当前阶段为{sampling_stage}。x_t.npy 是第 {step_index}/{num_steps} 步 {sampler_name} 去噪（t={timestep}）之前的状态，你的调整会被带进后面的去噪。越靠前的步，状态越粗糙：姿态里还带着噪声，手与物体之间的间隙有一部分会在后面的去噪里自己收拢；越靠后，状态越接近成片。这一阶段物体的运动和人体根部的位置、朝向已经确定，你调整的是身体各关节的姿态。previous_steps.json 记录了前面各步做过的调整。

全段 F={num_frames} 帧，{fps} FPS，前 {context_frames} 帧是给定的起始动作。用 x_t = np.load("x_t.npy", allow_pickle=False) 读取。x_t.shape 为 (F,)，每个元素是一帧的结构化记录。四个字段均为 float32，长度单位为米，旋转单位为弧度，{up_axis} 轴向上。

- x_t["{root_translation_key}"]，形状 (F, 3)，是人体根部在场景坐标系中的平移。
- x_t["{body_pose_key}"]，形状 (F, J, 3)，是 {body_model} 的 J={num_joints} 个关节的轴角旋转。每个三维向量的方向是旋转轴，长度是转角。关节 0 表示根部在场景中的朝向，其余关节相对各自的父关节旋转。关节顺序为 {joint_layout}。
- x_t["{object_translation_key}"]，形状 (F, 3)，是物体局部坐标原点在场景中的位置 p。
- x_t["{object_rotation_key}"]，形状 (F, 3)，是物体从局部坐标系到场景坐标系的轴角旋转。把某一帧的旋转转成矩阵 R，该帧物体局部顶点 v 在场景中的位置就是 R @ v + p（v 为列向量）。

场景里有{scene_entities}。{fk_joints_path} 给出了当前人体各关节在场景中的 XYZ 坐标，形状为 (F, J, 3)。场景几何在 {scene_path} 中。{scene_schema}。

你在本地工作区，可以用 shell 和 Python 写脚本、读写动作、分析网格。Python 解释器是 {python_executable}，NumPy、SciPy、PyTorch、trimesh、OpenCV 可用；{blender_executable} 可用于自己渲染。当前目录还可以直接使用一组现成的编辑操作：`[[HOI_EDIT]] inspect` 列出各帧段里两只手到物体表面的距离和头部朝向，`[[HOI_EDIT]] --help` 列出全部操作（手臂够向或握住物体、保持握点、头部看向物体、平滑关节等）。每个操作从 x_t.npy 出发写出 x_prime.npy。你也可以自己写脚本编辑。

current.mp4 是 x_t.npy 的预览，先按原速看完整段。每次写出 x_prime.npy 后，在当前目录删除上轮的 preview_done，再创建空文件 preview_request；新的 preview_done 出现时，candidate.mp4 就是刚写入的版本，`[[HOI_EDIT]] check` 给出编辑前后的对比。这个过程可以反复进行。

先判断这段动作离“让人看出这句描述”差在哪里，再挑最影响观感或物理可信度的问题动手。比如，人物是否面向并注视着正在操作的物体；该用哪只手、在哪些帧接近、握住、移动和放开物体；物体随人运动时，手在物体局部坐标系里是稳定贴合、主动滑动还是意外滑脱；某个关节是否突然一跳。每轮调整后回看问题帧段和前后几帧，再按原速看整段。如果局部修正带来了别处的牵扯，或描述的动作仍看不清，就换一个角度或测量方法继续。

把这一步选定的完整动作留在当前目录的 x_prime.npy，沿用输入的字段、形状、dtype 和坐标系。文字里简要说明改了哪些帧、为什么改，以及回看时观察到了什么。
