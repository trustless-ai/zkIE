# V2 framework: initial structural slice

This is the first reviewable increment, not a completed proof framework.

- `zkie-core` defines preliminary transcript and opening-verifier boundaries;
  it provides no cryptographic implementation.
- `zkie-graph` checks endpoint existence, port direction and edge kind,
  Claim endpoint kinds, transcript destinations, duplicate edges, and cycles
  in the combined Claim/Transcript dependency graph. Structural validation
  does not authenticate claims, enforce protocol soundness, validate active
  edge semantics, or prove the model relation.
- `zkie-engine` declares the shared Model operation contract. It does not yet
  implement inference, trace reuse, proving, verification, or a whitelist.

## Verification

On the Linux development machine, `cargo test --workspace --offline --jobs 1`
compiled the three crates and passed four graph unit tests. The tests cover a
valid acyclic dependency graph, a mixed-edge cycle, bad endpoints and duplicate
edges, and invalid node-kind combinations. No external dependencies were used.
The test ran under a dedicated coordinator grant and was released after success.
`cargo fmt` was unavailable on the machine; formatting was not verified.

## Remaining work

Precision, actual DataNode and OpNode interfaces and execution, active/inactive
Claim semantics, verifier-owned claim and transcript binding, reviewed
ProofDAGId selection, multi-token proof organization, component implementations,
benchmark instrumentation, and optional node logs remain to be implemented and
validated. A successful structural check alone must never be treated as an
accepted proof. Phase I core framework acceptance remains outstanding.

## Transcript 端口结构约束

依据 v1.2 §4.3 和 §5.3，算子最多各有一个 Transcript 输入和输出端口，每个端口可连多条边；这不实现 Transcript 聚合，也不认证挑战或证明关系。新增测试同时覆盖多入、多出和重复端口拒绝。命令 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1` 在测试机通过：5 个图结构测试通过，其他 crate 和文档测试通过。管理员明确许可单任务使用预留容量，并确认同 token 于 2026-12-14 02:09:55 +08:00 RELEASE。

## 验证方信任边界：公开数据的小型组合检查

依据 v1.2 §3.1、§4 和 §5.4，只有验证方预先登记的 ProofDAG 实现可以参与验证；调用方提供预期声明，重复注册和未知 ID 拒绝。公开终端检查由验证方持有的数据求值，失败和求值错误均可拒绝。组合测试使用全部公开的简单确定性关系，分别检查声明、关系与终端；改变公开输入、关系或声明均拒绝。这是框架接线测试，不是零知识证明、PCS 打开、完整图验证或安全性证明。具体 Claim 合并、公开数据终止策略、Transcript 聚合和认证承诺绑定仍按 v1.2 §9.3 待研究；受信任注册实现必须自行完成所有必要检查，单个终端检查不能单独接受模型证明。

在管理员明确许可的预留容量上运行 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：8 个单元测试及文档测试通过；本次验证窗口同 token 于 2026-12-14 02:20:31 +08:00 RELEASE。该切面不标记阶段 1 完成。

## 单次执行的 Hint 保存与缺项计算

按 v1.2 §2.1、§3.1，为单次执行提供内存中的 WitnessStore：先登记原生推理 Hint，缺失项才执行 Compute，已存项不得覆盖；失败的计算不保存结果。每个 Store 相互隔离，并记录数据来自 Hint 或计算。测试验证 Hint 不触发重复计算、重复写拒绝、失败后可重试及不同执行不共享。Store 不认证 Hint、不判断数值或计算关系，也未接入完整 Model 调度或证明；调用方须先登记所需 Hint，随后补齐缺项。

管理员批准预留容量后运行 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：11 项单元测试及文档测试通过，02:29:06 +08:00 同 token RELEASE。此切面无需决定 §9.3 中待研究的协议，不构成阶段 1 验收。

## 图节点与单次执行数据接线

为 Graph 增加只读节点类型查询，并新增借用固定图的 GraphWitness：构造时先检查图结构，Hint 和缺项计算只接受该图中存在的 DataNode；未知节点、OpNode 和有环图拒绝。GraphWitness 使用单次执行的 WitnessStore，不按 Claim/Transcript 证明方向推断 Compute 顺序。测试将图数据传入已有公开关系验证路径，并确认更改验证方公开数据仍会失败。NodeId 只是图内索引，不是密码学身份；该接线不认证节点内容、边上的 Claim 或证明关系，也不实现真实图执行或多 Token 证明。

管理员许可预留容量后，`timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1` 通过 13 项单元测试及文档测试；02:39:17 +08:00 同 token RELEASE。无需选择 §9.3 中待研究的协议；完整验证和阶段 1 验收仍未完成。

## 单次原生推理到 Hint 准备

新增可供统一 Model 实现调用的执行辅助函数：先结构检查图，只调用一次原生推理，将本次结果和 Hint 交给图数据存储及出证回调。重复、无效 Hint 或推理错误会阻止出证回调；出证错误向调用者传播。测试覆盖同次 Hint 复用、仅算缺项、调用次数和失败路径。出证回调必须自身负责生成完整证明，该辅助函数既不认证 Hint，也不保证外部 Model 实现一定使用它；验证仍由独立验证器负责。

离线 workspace 测试命令 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：16 项单元测试及文档测试通过；coord 许可预留容量，02:51:48 +08:00 同 token RELEASE。无密码学证明或 Model 端到端验收。

## 统一 Model 接线测试

用仅限测试的公开确定性小模型实现既有 Model 接口，三项输入在同一次推理中生成、经同次 Hint 进入出证回调，再由验证方对预期输入和输出独立检查；测试错误输入与输出会拒绝，并核查证明路径只调用一次原生推理。该测试的 proof 是公开输入向量，不是密码学证明，也不是多 Token 推理或模型证明验收。没有更改 Model 公开接口或决定任何 §9.3 协议。

离线 workspace 命令 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：17 项单元测试及文档测试通过；预留容量经 coord 许可，02:52:44 +08:00 同 token RELEASE。

## 执行阶段可观测性

可选事件记录覆盖图结构检查、原生推理、Hint 准备、出证回调的开始、结束、耗时及成败，不传递输入、Hint、Witness 或 Proof；未启用时不读取时钟、不输出。观察者由调用方提供并受信任，不应干预执行或 panic。测试验证开启与关闭的返回一致，失败后没有后续阶段事件。出证回调内的所有工作仍合在一个阶段，尚非 §2.3 的四项 benchmark，也没有节点级日志。

经 coord 许可预留容量运行 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：19 项单元测试及文档测试通过；03:11:45 +08:00 同 token RELEASE。

## §9.1 第一步验收逐项盘点

| 验收项 | 当前实际状态 | 后续缺口及依赖 |
|---|---|---|
| 统一 Model 接口 | 四项操作抽象已定义；公开小模型测试调用 | 真实模型实现、单次轨迹复用由各实现保证，未验证完整模型 |
| Node / Edge / Port | 图结构、节点类别、端口、边、环和部分端口规则已检查；GraphWitness 仅接受图中 DataNode | DataNode/OpNode 的完整 compute、commit、prove、verify 与 Claim 状态和实际执行尚未实现；结构合法不等于证明有效 |
| Precision | 未实现 | 表示与误差/舍入规则需要结合 §3 和 POC 数值实验；不能将舍入当精确缩放 |
| 可插拔机制 | Transcript、opening-verifier trait 和验证器注册框架为初步边界 | 无真实 Transcript、PCS 或协议实现，注册实现必须审查；具体协议接口可按需要完善 |
| 多 Token 统一证明组织 | 仅有多项公开输入的接口测试 | 未实现真实多 Token 原生推理、轨迹/采样关系及统一出证和验证 |
| 统一基准 | 未实现 | 需独立测静态承诺、推理、证明部分及验证，避免把集成 prove 中的推理重复计时 |
| 可选节点级日志 | 已有本次执行的粗粒度阶段事件 | 尚无各 DataNode/OpNode、commit/compute/prove/verify 的节点级事件；不得记录私有 witness 或影响 transcript |
| 完整验证职责 | 已有注册分派与公开数据的小型测试 | 真实关系覆盖、Claim 与终端绑定、挑战重建、白名单固定图及动态输入绑定尚未完成 |

§9.3 中 Claim 合并、公开数据终止策略、承诺发布、Transcript 聚合/布线等仍需研究；本次不选择这些协议。可以先独立完善节点抽象、非协议性的执行与日志和 benchmark 测量边界；需要特定协议才能有意义的密码学验证保持未实现，不能用测试假件代替。这里只记录待研究范围，尚未碰到必须立即决定某一具体协议的问题。

## DataNode 计算事件和非重叠阶段计时

GraphWitness 可选记录实际缺项 Compute 的节点 ID、开始/结束、耗时和成败；Hint 或已有值复用不产生 Compute 事件，非法节点不执行也不记录，失败不写入结果。事件不包含数据，观察者是受信任的调用方代码。结合执行事件新增计时提取：只接受四阶段完整、按序、成功的事件；分别保留结构检查、原生推理、Hint 准备和出证回调时间，其中已测证明部分是 Hint 准备加出证回调，不包含推理或结构检查。若有出证工作发生在这两段之外，该值不是完整证明耗时。静态承诺和验证仍须单独测量；这不是完整四项 benchmark，也不实现 OpNode 的事件。

测试覆盖实际记录事件、失败、Hint 不重复计算、非法节点、事件缺失/乱序/失败拒绝以及推理与证明部分不重叠。经 coord 许可预留容量运行 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：21 项单元测试及文档测试通过；03:32:14 +08:00 同 token RELEASE。

## 统一 Model 的四项计时调用路径

Model 统一接口增加带可选观察者的证明入口，原 prove 默认走同一入口且关闭观察；Model 实现须保持开启/关闭时证明路径一致。benchmark runner 依次调用同一 Model 的 commit、独立 inference、带事件 prove 和 verify。实际测量静态承诺、独立推理和验证 wall time；集成 prove 记录总 wall time，从中扣除事件记录的本次原生推理，剩余作为证明部分（包含图检查、调度和插桩开销），避免将 prove 内推理重复计入。分别保留 prove 总时间与其内部推理时间，便于核对。独立 inference 与 prove 是两次调用，随机采样模型的输出允许不同。新建/复用标签由调用者明确提供，并非自动认证；预期声明由验证方提供，声明与输出及证明的绑定仍由实际 Model 验证实现负责。

当模型调用失败、事件不完整/乱序/失败、推理时间超过 prove wall time 或 verify 返回错误时，不返回成功结果。公开测试模型验证调用顺序、两次推理次数、计时分解、错误声明拒绝及无事件拒绝；其 proof 不是密码学证明。本实现不决定 §9.3 协议，也不代表真实模型 benchmark 已验收。事件由受信任模型与观察器产生，测试不能证明任意实现计时或密码学行为诚实。

经 coord 许可预留容量运行 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：23 项单元测试及文档测试通过；03:52:05 +08:00 同 token RELEASE。

## 全 Active ClaimEdge 的结构收集和插桩回归

提供限定于全 Active 情况的 Claim 收集器：验证固定图结构后，每条 ClaimEdge 恰收一个 Claim，缺失、重复、未知边和 TranscriptEdge 均拒绝。收集器只检查覆盖，不认证 Claim 的值、计算关系或终端；测试明确展示覆盖完整但公开终端不匹配时仍由独立验证器拒绝。它不实现 Inactive：合法断开必须由相应算子关系及验证实现证明，不能因静态许可或没有 Claim 就接受。多 Token 下分支可否整体断开也仍待具体算子和协议实现，不在本次作决定。

补充同一公开 Model 输入分别调用 prove 和 prove_observed 的回归，核对返回值一致且可独立验证；这只能验证该测试实现，不保证任意实现或观察者无副作用。观察者为受信任插桩，不改变协议、输入及输出是 Model 实现的职责。

经 coord 许可预留容量运行 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：26 项单元测试及文档测试通过；04:11:53 +08:00 同 token RELEASE。本次没有真实密码学证明或多 Token 模型验证。

## 可复用多线性表求值与公开表检查

Core 实现通用多线性扩展求值：调用方提供满足环运算法则的类型和布尔超立方表，严格检查表长与维度；常数表受支持。具体实现采用第 0 个坐标对应索引最低位，是本实现明确记录的可逆工程约定（Terra 已决定），不是对证明格式或域的架构决定。Graph 的独立辅助函数可用验证方提供的公开表求值以检查 Claim；它不授权任何 ProofDAG 使用公开终端，不认证私有承诺，不替代关系证明。依赖方向 Graph → Core，未引入外部依赖。

经 coord 两次许可预留容量，离线 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1` 最终 30 项单元测试及文档测试通过；覆盖全部三变量布尔角点、独立手算非布尔点及坐标顺序、常数和错误维度、公开表 Claim/点/长度不匹配。测试中 F17 仅是数学测试工具，不代表选择生产域或协议。最终窗口 04:32:23 +08:00 同 token RELEASE。

Inactive ClaimEdge 仍需由相应算子证明选择规则、绑定真实路由并让验证方检查；其他 Active 依赖仍须验证，多 Token 只有整段都不需要才可整体断开。当前全 Active 收集器不提供默认放行；具体路由证明、Claim 合并及公开数据终止策略仍按 §9.3 研究。

## 精确缩放的 Claim 代数转换

按 v1.2 §3.2，在调用方已独立验证并绑定目标数据与源数据严格满足 `target = scale * source` 的前提下，将 `(point, value)` 转为 `(point, scale * value)`；点保持不变。该函数仅做代数计算，不验证比例、倍率或 Claim，不适用于舍入、截断或独立量化。调用者不可把函数返回视作关系证明。代码级选择（Terra 已决定）：接口名称显式标注假设精确关系，倍率由调用方提供，不加入默认舍入或选定生产域。

用测试域独立计算整张缩放表，在布尔点和非布尔点验证求值可交换；覆盖零、一、正值和负值倍率，另验证修改目标表时不能通过公开表检查。经 coord 许可预留容量运行 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：32 项单元测试及文档测试通过；04:51:30 +08:00 同 token RELEASE。未实现精度规范、关系证明或舍入协议。

## 承诺型 DataNode 的 opening 验证边界

按 §4.4 实现静态和动态承诺终端的通用检查：验证方提供已经按协议绑定的承诺及上游验证所得的预期 Claim，逐项交给可插拔 OpeningVerifier；空 Claim、数量不匹配以及任一 opening 拒绝均失败。不能用 proof 自带根或点替代验证方数据；调用方仍需重放挑战、保证上游 Claim 认证和完整覆盖。Virtual 节点不通过此 PCS 终端，未引入合并协议或隐式断边。

测试使用公开表直接求值充当透明验证器，验证共同承诺、多 Claim、错误根/点/值、数量错误及失败传播；这不是密码学 PCS 或真实 opening proof。下一步要形成真正承诺证明，必须有经过评审的具体 PCS/域与 Transcript，并证明承诺先于挑战、Claim 来自上游验证；这些现未实现，不能由本适配器补齐。可选路径包括采用已有经审查的 PCS 库或先验证与其兼容的最小实现；具体领域、协议与安全条件应在实际选择前依现有设计和测试证据评估，不在此设默认值。

经 coord 许可预留容量运行 `timeout 180 cargo test --workspace --offline --jobs 1 -- --test-threads=1`：34 项单元测试及文档测试通过；05:11:57 +08:00 同 token RELEASE。测试验证的是适配与错误传播，尚非阶段 1 的真实证明验收。

## 可替换 WHIR 组件与共享 Transcript

按 Jimmy 已确认的方案 A，`OpeningVerifier` 使用关联类型传递验证方维护的上下文，Graph 不引用 WHIR 类型；承诺终端把同一上下文传入每个 opening 验证。新增独立 `zkie-whir` crate，显式配置版本、变量数和安全参数，提供 Goldilocks / 旧版 p3-whir commit、共享上下文以及 opening/verify。Prover 的 commit 与 Verifier 的 bind_commitment 在同一上下文中以相同顺序绑定承诺；接口拒绝没有在该上下文绑定过的承诺。声明、证明图身份、先后顺序及上游点和值的正确性仍由经审查的上层协议负责；上下文记录承诺存在不自动证明其在所有相关挑战之前绑定。失败的验证上下文不可作为成功状态继续使用。

字节标签和消息采用长度加每 7 字节一域元素的有界编码，并为 challenge 请求与 commitment 添加固定标记；这是版本 1 的代码级编码选择，须随验证规范绑定，不代表跨版本证明可互换。参数无生产默认值；测试的 32-bit 安全参数仅供快速测试。后端不实现 proof 序列化、承诺发布、图布线、数值/舍入规则或完整 Model 证明；此次接线没有经过生产安全审计。

离线锁定依赖和供应源说明见 `vendor/README.md`。旧版 vendored 源自公开 main 的精确 tree；该快照含项目本地改动，不声称等同未检查的上游发行包。

隔离组件中真实 8 轮一次 Sumcheck 接 WHIR opening 后，干净 V2 接入版通过相同关系测试及错误声明、总和、消息、轮数、承诺拒绝；接入版还以独立 Lagrange 公式核对终点，检查未绑定承诺、参数、维度、上下文编码和同一承诺两次单点 opening。多次 opening 为顺序独立证明，不是批量协议。测试使用 `security_bits=32, pow_bits=10, num_variables=8`，不代表生产安全性。`cargo test --locked --offline --workspace --jobs 2 -- --test-threads=1` 在 coord 预留容量下 39 项单元/集成测试及文档测试通过；最后同 token 于 2026-12-14 07:27:42 +08:00 RELEASE。真实模型、生产参数选择、恶意 proof 解码、端到端图证明和安全审计均未完成。

## 全 Active 图验证编排

新增仅针对全 Active 固定图的验证编排：验证方提供经审查的图和节点顺序，构造时检查图和顺序覆盖全部节点、无重复且符合 ClaimEdge 与 TranscriptEdge 的依赖；不为互不依赖的节点自动选择 transcript 聚合方式。验证时先拒绝缺失、重复或未知节点 proof，以及缺失/重复/未知 ClaimEdge；所有节点看到同一份不可变的 Claim 集合，按预定顺序交给验证方提供的节点检查函数，任何节点错误立即传播并停止后续节点。空图拒绝。

安全边界：该机制不决定哪个图或节点实现获准、不验证节点关系或终端、不认证 Claim 或挑战、不实现 Inactive；调用方必须使用经审查的固定图与验证实现，正确处理协议和上下文。公开数据的三节点测试仅用于检查调用与错误传播，不是密码学证明或多 Token 模型验证。该工作不预设 §9.3 的公开数据终止、承诺发布或 transcript 聚合策略。

代码级选择（Terra 已决定）：由验证方显式提供固定节点顺序并检查两类边依赖，不按节点编号隐式决定顺序；输入须全覆盖后才开始调用验证函数。

经 coord 许可预留容量运行 `cargo test --locked --offline --workspace --jobs 2 -- --test-threads=1`（600 秒上限）：40 项单元/集成测试及文档测试通过；2026-12-14 07:36:51 +08:00 同 token RELEASE。

### 线性 Sumcheck 组件边界（Phase I）

Core 提供对单个多线性表的布尔超立方求和归约：绑定版本、变量数和声明和，每轮先绑定两个端点值再取挑战，由验证方顺序重放，输出仍待认证的终点 Claim。首个坐标对应表下标最低位。字段运算及规范编码由可替换适配器提供；调用方必须在同一 Transcript 中提前绑定预期承诺、应用声明及所选协议／字段上下文，并在归约后认证同一承诺上的终点；失败后不得复用该 Transcript。归约本身不验证模型关系，也不提供零知识保证。

真实 WHIR/Goldilocks 集成测试使用 8 变量、32 位测试安全参数、10 位 PoW（仅供测试），以独立插值计算核对终点并验证 opening；错误声明、求和、轮消息、轮数与预期承诺均拒绝。离线 locked workspace 测试 41 项通过。此测试不确定生产参数，也不构成安全审计；承诺发布、图 Claim 聚合与公开数据终止策略仍各自待定。

### 乘积求和的二次 Sumcheck（Phase I）

Core 增加两个多线性表乘积的求和归约。每轮绑定 0、1、2 三个求值后再取挑战，验证器检查逐轮一致性并独立重放；该插值要求所选域的特征不为 2，并由适配器提供正确的 1/2。两个输入表采用相同维度和最低位优先的坐标顺序。调用者必须在归约前按约定绑定两个预期承诺、字段／协议上下文和应用声明；验证器必须在同一 transcript 中分别认证两个表在归约终点的求值，检查两值的乘积等于归约终点。归约成功本身不是完整证明，也没有实现逐元素乘法节点关系、承诺发布或图路由。

小型真实 WHIR/Goldilocks 测试先承诺两个 8 变量表，独立直接计算其终点，再顺序验证两个 opening 和乘积关系；错误声明、求和、消息、轮数、终点或预期承诺均拒绝。32 位安全参数和 10 位 PoW 仅用于测试，不是生产参数或安全审计。locked/offline workspace 共 42 项通过。

### 乘积归约的认证终点组合边界（Phase I）

Graph 层提供单个乘积求和归约的组合验证：验证器先重放 Sumcheck，再按固定顺序验证两个预期承诺在该终点的 opening，最后检查认证值的乘积等于归约值；任一环节失败即拒绝。真实 WHIR 测试经此入口验证两个承诺；独立小测试覆盖第二个 opening 出错及两个 opening 均通过但乘积不符。locked/offline workspace 共 43 项通过。

调用方仍须在挑战之前选择并按角色绑定预期承诺、应用声明、字段和协议配置，并在失败时丢弃上下文。该组件不证明承诺发布来源、逐元素乘法、图中节点身份和边的认证、图覆盖或模型推理，也不确定公共终止或路由策略；测试参数不是安全审计。

### 逐元素乘法的单点求值归约（Phase I）

对两个同维多线性表定义逐元素域乘法输出表。给定验证方的输出求值点与值，Core 使用该点的等式多项式将输出求值归约为布尔超立方上三个多线性因子的乘积和，再以逐轮三次 Sumcheck 归约为两个输入在共同终点的求值。输出点、输出值和每轮四个求值在取相应挑战前绑定；验证器独立重建等式权重。首坐标对应索引最低位。实现的插值使用 1/2 与 1/6，要求所用域的特征不是 2 或 3；Goldilocks 适配器提供这两个值。

8 变量、非布尔输出点的测试从独立逐元素乘积表直接计算输出，并以真实 WHIR opening 验证两个输入终点；错误输出值、点、轮消息、轮数、输入值和承诺均拒绝。locked/offline workspace 共 44 项通过；WHIR 的 32 位测试安全参数及 10 位 PoW 不代表生产安全。该实现验证的是一个给定输出求值关系，不单独认证输出 Claim，不自动证明整个输出表，也未接入图或统一 Model。调用方必须事先按协议绑定两个预期输入承诺、声明、角色、配置及验证方选择的输出 Claim，认证终点后检查等式权重乘两个输入值。公开终止、承诺发布、图路由、数值转换和多 Token 完整 POC 仍未确定或未完成；失败上下文不得复用。

### 固定小图的乘法关系验证测试（Phase I）

测试中验证方持有两个预期输入 WHIR 承诺、完整公开输出表及固定图；先把承诺和公开表绑定到同一 transcript，再导出输出点，独立计算该点输出值。AllActivePlan 按验证方指定顺序调用真实三次乘法归约、两个输入 opening 和公开输出校验，并检查所有边的 Claim 与归约终点一致。测试使用 256 元素、8 变量和测试专用 WHIR 参数；错误输入 Claim、输出值、公开表、承诺顺序及证明消息被拒绝。locked/offline workspace 共 45 项通过。

这是测试限定的全公开输出单算子固定图，输入承诺来源由测试方预先信任；并非通用公开终止策略、承诺发布方案、统一 Model 的多 Token POC 或完整模型证明。图身份／承诺发布、真实推理及数值语义、生产参数和安全审计尚未由此确定；测试本身没有证明任意图的路由安全。

### 统一 Model 的乘法短路径测试（Phase I）

测试专用域乘法 Model 使用统一 `Model` 的 commit、inference、prove 和 verify 接口，处理 256 个域元素。prove 通过通用执行辅助函数只调用一次本次原生乘法并复用输入 Hint，接续真实 WHIR 承诺、三次 Sumcheck 和固定图验证；验证方预先持有权重承诺、独立取得的输入承诺和完整公开输出，错误输入承诺及输出均拒绝。测试还检查阶段观察事件。locked/offline workspace 共 46 项通过。

这是测试代码中的可运行 Model 接线，不是已交付的 `models/` POC 或多 Token 自回归证明；256 个元素不等于 256 个 token。测试直接使用域乘法和公开输出，未规定原生浮点转换、精度、承诺发布或一般图路由；输入承诺的可信来源由测试外部假设。WHIR 测试参数不是生产安全参数，也未完成安全审计。

### 可调用的域乘法 POC（Phase I）

`models/poc-mul` 提供统一 Model 接口的固定 256 元素 Goldilocks 域乘法和独立可运行示例。证明方复用一次推理轨迹，使用 WHIR、乘法归约及固定图检查；验证方可单独构造，不持有权重、输入或证明方的承诺数据，必须自行取得可信权重承诺、输入承诺与公开输出。独立测试覆盖分离的证明／验证实例及错误输入承诺、错误输出、缺少证明方数据等拒绝；locked/offline workspace 共 47 项通过，示例运行成功。

这是域运算短路径，256 个元素并非多 Token 推理；公开输出和承诺可信来源是此 POC 前提，不是通用发布或公开终止策略。未完成原生浮点与精度研究、通用图路由、完整多 Token Model POC、证明传输编码或生产安全审计；示例使用低安全测试参数。

### 两个域乘法的中间 Claim 串接测试

固定关系 `out = (a*b)*c` 使用相同的 Goldilocks 域及坐标语义。验证方自持三个输入承诺和完整公开输出；先绑定这些资料，再顺序验证第二个乘法归约及第一个乘法归约，将第二个归约要求的中间点与值直接用于第一个归约，最后在同一 transcript 顺序验证三个真实 WHIR opening。中间值不作为可信输入，也不另行承诺。256 元素测试以直接逐元素运算核对输出和中间求值；错误中间值、公开输出、输入承诺及第一算子证明消息被拒绝。locked/offline workspace 48 项通过。

这是测试限定的固定串行链，不是可供一般图使用的路由协议或统一 Model 的两算子实现；验证方对输入承诺来源及公开输出的信任仍是前提，测试参数不代表生产安全，也不是多 Token 推理或完整模型证明。不同数值语义、通用 Claim 路由和承诺发布仍需分别解决。

### 线性与非线性组合的数值候选实验

独立数值实验比较 `tanh(x+y)`：`x,y` 分别取 [-4,4]、步长 1/32 的 257×257 个二进制可精确表示的样本。倍率 8、16、32 分别比较最近舍入（半数远离零）和向零截断；候选表覆盖 [-8,8]，输出也按同一候选规则量化。查表输入采用本次原生加法结果的量化边界值，误差对照运行环境的 f64 `tanh`，不是高精度真值或全域误差上界。表大小是单列 i32 逻辑大小，不含承诺及证明开销。

| 倍率 | 候选规则 | 表项 | 分别量化后相加与先相加再量化不等的样本数 | 最大整数残差 | 最大绝对误差 | RMSE |
|---|---|---:|---:|---:|---:|---:|
| 8 | 最近、半数远离零 | 129 | 16384 | 1 | 0.088429944 | 0.029128511 |
| 8 | 向零截断 | 129 | 24576 | 1 | 0.215326340 | 0.112087421 |
| 16 | 最近、半数远离零 | 257 | 16512 | 1 | 0.052216034 | 0.016477128 |
| 16 | 向零截断 | 257 | 16512 | 1 | 0.093476304 | 0.054006720 |
| 32 | 最近、半数远离零 | 513 | 0 | 0 | 0.015321520 | 0.007021539 |
| 32 | 向零截断 | 513 | 0 | 0 | 0.031249775 | 0.024551834 |

倍率 32 恰好覆盖该采样网格，因此残差为零不可推广。运行命令为 `cargo run --locked -p zkie-poc-mul --example linear_lookup_study`；locked/offline workspace all-targets 共 50 项测试通过。当前只是数值研究，没有 Lookup 证明、Model、承诺或生产语义；浮点库和更广输入范围未交叉验证。

真正接成线性与非线性证明仍需确定：量化边界及带符号舍入／范围和残差关系如何证明；固定 Table 的版本、承诺、成员关系及输入输出编码如何绑定；同一中间 Claim 如何跨算子验证。可选择直接验证带残差的算术关系，或约束到精确可表示的子域后验证；前者覆盖更广但增加关系和位宽成本，后者更简单但需证明适用条件。Lookup 协议及其认证边界尚待设计／验收，本实验不选择其中任何路线。

### 精确域加法接乘法的小切面

固定关系 `out = (a+b)*c` 在同一 Goldilocks 域及坐标约定下验证。验证方预先持有三个可信输入承诺及完整公开输出，绑定后重建输出点；乘法 Sumcheck 归约到输入点，验证该点上的中间值等于两个输入求值之和，并使用三个真实 WHIR opening 在同一 transcript、同一点认证输入。直接逐元素结果及独立多线性求值用于正例核对；错误中间值、输入值、输出、承诺和归约消息均拒绝。locked/offline workspace all-targets 共 51 项通过。

这是测试限定的精确域关系组合，未接入统一 Model、通用图路由或 Lookup；验证方仍需独立获得可信承诺与公开输出。它不验证浮点加法、量化、舍入或模型推理，低安全测试参数也不代表生产安全。Lookup 的表身份、发布、认证及数值语义仍待解决。

### 统一 Model 下的域加法→乘法组合

`models/poc-mul` 的 `add_mul::AddMulModel` 用统一 Model 接口实现固定 256 元素 Goldilocks 关系 `(a+b)*weight`。证明方执行一次原生域计算，复用该次轨迹的两个输入与中间和；验证方可不持有权重或输入，使用外部可信权重承诺、两个有序输入承诺和公开输出，在同一 transcript 内重放乘法归约、检查同点加法关系并验证三个真实 WHIR opening。独立验证实例接受正确证明，拒绝错误公开输出、错误输入承诺顺序、错误权重承诺及缺少证明方数据；观察事件检查一次证明仅开始一次原生推理。locked/offline workspace all-targets 52 项通过。

此实现是单个固定域关系 POC，不是通用图编排或完整 POC 2；承诺来源仍需外部认证，公开输出是该固定例子的前提。它不验证 Lookup、浮点转换、舍入、多 Token 推理或生产安全参数。

### 验证方持有公开整数表的成员检查

Graph 提供透明的精确整数对成员检查：验证方外部认证完整表和逐项输入，检查每个输出对应的 `(输入,输出)` 是否为表项；要求非空、长度一致，允许表中重复行及一输入多输出，明确是集合成员关系而非函数唯一性。测试覆盖边界整数、错项、长度、空输入和公开 checked-add→查表组合。locked/offline workspace all-targets 共 55 项通过。

该检查不是密码学 Lookup 证明，不隐藏输入，也不认证表来源、输入来源、整数字段映射或跨图 Claim；调用方必须独立确定这些边界。对后续私有输入，有两种需研究的候选：一是经审查的 LogUp 型有理恒等式与逐轮 Sumcheck，绑定输入、表及计数／分母终点，支持批处理但需要完整的挑战顺序、计数语义和 PCS 认证；二是逐项索引及表值 PCS opening，需额外证明索引范围、表地址与输入／输出绑定，简单直观但每项 opening 成本可能较高。两者均需认证固定表身份、整数编码及图 Claim，不能由本次透明检查推出；未选择协议，也未接 Model 或生产图。

### Indexed Lookup 候选与公开函数 oracle

固定旧版 `9fc37f6` 的 indexed 关系及两条 V2 候选、尺寸/成本、信任边界和验收条件见 `docs/v2-lookup-options.md`。未选定或实现私有 Lookup 协议。现有 WHIR opening 点由验证方提供且公开，直接用私有索引作点会泄露索引；私有索引版本还需要经审查的范围、选择与认证连接。

独立增加验证方自持公开表的 indexed oracle：每个有效索引对应唯一表值，显式有效长度与存储 padding 分离；重复查询允许，错值、同形状错表的输出以及非法 padding 索引拒绝。它不验证表或索引来源，也不是私有证明。locked/offline workspace all-targets 共 57 项通过。

### 精确域点积组件

`zkie-poc-mul::dot_product` 提供 256 项 Goldilocks 点积的独立证明和验证：先按左右顺序绑定两个承诺，再以同一 transcript 执行逐轮乘积 Sumcheck，并在其终点对两个预期承诺分别验证 WHIR opening。验证方必须自行取得可信的两个承诺和预期和；证明方返回的承诺不能自行成为可信声明。测试使用明确指定的 32-bit / 10-bit PoW 参数，仅用于组件验证，不是生产安全参数。

此组件对应线性层的单个域点积，尚未实现矩阵层、多 Token、量化、舍入、Lookup、一般承诺发布或完整模型证明；不改变这些待决语义。测试覆盖独立预期承诺及结果、次序、错误承诺、终点值、归约消息和输入维度的拒绝。

### 共享输入的逐行域点积

`dot_product::prove_linear_rows` 一次承诺 256 项输入，并复用同一输入承诺的证明数据，对每个权重行分别生成点积 Sumcheck 和 WHIR 打开。验证方持有可信的共同输入承诺、按行排列的权重承诺和对应输出，逐行检查；不从证明方获得的承诺自动建立信任。测试覆盖两行的独立预期结果、行顺序、错误输入和输出、错误数量与形状。各行使用独立 transcript 和证明；这不是批量归约、统一多 Token 证明或完整线性层/GPT-2，也未决定精度、发布、路由和 Lookup。测试参数仍仅供测试。

### 透明 indexed LogUp 小实验

`models/poc-mul/examples/logup_transparent.rs` 是固定可信表上的透明实验：验证方自持表及有序索引，所有查询值和计数均完整公开。按顺序绑定表、索引与三列 WHIR 承诺后才采样 alpha/beta，验证方从公开列重算分数叶并检查 LogUp 有理和；再在完整列进入 transcript 后采样共同求值点，分别打开查询索引、查询值和计数三个承诺并对照公开列的求值。计数由验证方按索引重算；分母为零、非规范 padding、超界及空输入直接拒绝。表以位置定义唯一输出，重复查询按次数累计。这个实验对列与分数叶做全量检查，没有 GKR/fractional sumcheck 的压缩叶认证，不隐藏索引或值，不是零知识或私有 Lookup，也未规定生产表发布、路由、数值或安全参数；WHIR 参数仅供测试。

离线复现：`cargo test --locked --offline -p zkie-poc-mul --example logup_transparent -- --test-threads=1`（需按本机配置已有的锁定依赖）。样例将量化整数表和独立公开索引 oracle 对照，测试重复索引、乱序、错行、同形错表、计数篡改、非法 padding 和越界；概率性检查与密码后端尚未审计。

### PCS 后端归属调整

WHIR/Goldilocks 适配从独立 crate 迁入 `zkie-core::pcs::whir`；抽象接口仍在 Core，Core 不依赖 Graph、Engine 或 Model。组合测试移到 Model 层；后端实现除 crate 引用路径外保持一致，参数、消息与 transcript 顺序不变。Cargo.lock 仅调整 workspace 包和直接依赖归属，第三方锁定版本不变。本次不更改 vendor、证明协议或生产参数。

### 官方 PCS 依赖

按 Jimmy 的决定，Core PCS 使用 crates.io 官方 `p3-whir` 与 `p3-merkle-tree` 0.7.0，移除旧 vendor 及 workspace 全局覆盖。锁文件记录官方 registry 与校验和，其他锁定包不变；此前隔离测试确认当前工作区不需要旧 vendor 辅助方法。本次不改变证明关系、参数或 transcript。

### POC 2：公开中间索引的线性到非线性模型

`PublicLinearLookup` 通过统一 `Model` 调用：一次执行计算 256 个精确非负整数和，以和为索引查询调用方预先选定的单值公开表；证明复用本次输入轨迹。验证方自持输入承诺、表、公开中间索引及输出：同一组索引先逐项验证表输出，再作为线性关系的公开多线性值，在 transcript 绑定后以随机点验证与两个 WHIR 输入 opening 相加一致。示例覆盖真实运行、独立整数 oracle、错误连接、同形错表、错误输出及错误输入承诺。

证明检查的是 Goldilocks 域加法；要将它解释为无环绕整数加法，验证方必须另行可信地知道承诺输入的整数范围。本模型没有输入范围证明，证明方的输入检查不能替代验证方的保证。表和中间索引全部公开；表直接逐项验证而不是私有 LogUp。当前输入已是非负整数，没有浮点原生推理、量化误差或舍入证明；也没有一般图路由、完整多 Token 推理或生产安全参数。这是可运行的透明 POC 2 切面，不表示 §9.1 全部精度转换与 Lookup 研究已完成。

### POC 2：公开精确二进制网格的精度连接

`ExactDyadicLookup` 通过统一 Model 复用透明线性到查表证明。验证方自持每个 f64 输入并逐项检查只接受 `[0,7/4]` 的四分之一网格；输入乘 4 得到精确整数，任何非网格、非有限或越界值拒绝，不设舍入。验证方从这些公开输入重新生成两份承诺并验证现有 WHIR 链；公开中间索引继续同时用于线性关系与固定平方表。平方表输出比例为 16，最大输入编码 7（3 位）、和 14（4 位）、平方 196（8 位），远小于 Goldilocks 模数，故该范围不环绕。

示例的 256 个位置覆盖 64 个输入对，对照原生 f64 `(x+y)^2` 的最大残差为 0；该结论只适用于此精确网格。测试拒绝非网格、越界、NaN、篡改输入、中间连接及输出。表和输入都公开，验证方自行量化和承诺，并不证明任意私有输入的范围或浮点转换；没有定义一般舍入、私有 Lookup、非精确输入误差或生产安全参数。其它数值研究仍需后续决定，不能将零残差推广到一般网格。

### 可复用 Mul 节点切片

`zkie-graph::mul_node::MulNode` 复用既有有限域逐元素乘法与 cubic Sumcheck 归约；Mul 和 AddMul 模型均调用该节点的 compute/prove/verify。归约返回的终点仍须由调用方检查乘积并用验证方预期承诺认证，不能把该节点视为完整图证明。本切片尚未实现通用可执行 DataNode、Engine 串行 DAG 执行或先浮点后量化轨迹。

### 先浮点、后量化的轨迹样例

`native_float_trace` 先执行一次原生 f64 逐元素乘法并保存本次输入、权重与输出，再对四分之一网格精确量化，使用已有 Mul Model / WHIR 验证域关系；测试记录 `native → quantize → prove → verify` 和原生调用恰好一次。当前 Mul Model 内部仍执行一次域运算，不是重复原生浮点推理；这只是样例级编排，尚未证明 Engine 已自动接管轨迹。输入与参考为公开，拒绝非网格和 NaN；只覆盖精确网格，不证明一般 IEEE-754 运算、通用量化或隐私。

### DataNode 终点小切片

Core 新增与后端无关的 opening prover 接口，WHIR 实现沿用原有调用。Graph DataNode 的 Static/Dynamic 通过验证方预期承诺验证实际 opening；Virtual 比较上游已验证 claim 的点和值，不单独认证上游。Precision 当前只是调用方负责绑定的非零比例元数据，不定义舍入或验证缩放关系。真实 WHIR 测试覆盖两类承诺节点和 Virtual 正反例；尚未由通用 Engine 调度这些节点。

Mul 和 AddMul 的实际 verifier 已通过 DataNode 认证各自的静态权重与动态输入 opening；原有模型关系与 transcript 未改。此步骤没有把 Prover 编排或通用串行图执行迁入 Engine。

Graph 增加携带 Type/Subtype/Precision 的 `OpNode` 接口；`ConfiguredMul` 的 compute/prove/verify 委托既有 Mul 关系和 cubic Sumcheck。真实 WHIR 测试继续独立验证两个终点。此接口本身不认证终点或构成调度器；Model 尚未以配置节点实例全面接入 Engine。

### 串行计算 DAG 切片

Engine `serial::execute` 检查调用者固定的图顺序后逐节点调度，并传播节点错误。Mul 和 AddMul 共用这一计算调度与 `ConfiguredMul`；后者的加法中间结果被保留作本次证明 Hint，不重复计算加法。测试包含缺节点、节点失败和两个 Model 的真实计算／证明回归。此切片只将计算调度移入 Engine；证明归约、承诺和证明期边验证仍由模型组装，结构顺序检查也不是证明安全性检查。

### 原生浮点 Model 单次轨迹

`NativeFloatMul::prove` 通过统一 Model 和 Engine 执行一次原生 f64 推理，保留该次输入 Hint 和输出，随后才精确转换并调用现有域 Mul 证明。测试通过实际 Model 入口检查原生推理只执行一次、Inference→Hint→Proving 顺序，以及验证和错误输出拒绝。内层域 Model 仍执行自己的域计算；不是第二次 f64 原生推理。当前验证方持有公开输入、输出和可信权重承诺；精确网格之外拒绝，未证明一般浮点执行，也尚未将整个证明 DAG 的调度移出 Model。

### 固定证明图串行接线

Mul、AddMul 的 Model 分别构造并持有固定证明图；Engine 校验节点顺序、类型和所有预期 Claim 边，再串行调用相同的 `ConfiguredMul` 归约和 Static/Dynamic `DataNode` opening。验证方使用自己持有的图、权重和输入承诺及输出，两个算子间的加法中间 claim 与各输入 opening 必须一致。证明期的承诺、归约和终点验证已从 Model 移到 Engine 的受限 `fixed_mul` 路径；只支持这两个人工审查的固定图，不是任意 DAG 的自动布线、批量或通用协议。Virtual DataNode 已有独立正反例，但这个固定 AddMul 路径仍在 Op 检查中验证线性中间 claim，尚未用 Virtual 节点调度。

原生浮点 Model 从统一 `prove` 入口运行一次 f64 inference、保留轨迹后进行精确网格转换并调用上述路径；事件测试检查 inference、Hint、Proving 顺序及原生调用次数。内部仍执行域计算，不证明一般浮点运算；验证方持有公开输入和可信权重承诺。既有测试参数仅供实验，公共终点与图路由等尚未定的通用协议未由该固定路径确定。
