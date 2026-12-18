# 原生浮点线性与查表 POC

这是 Phase I 第三步的公开小模型：对 256 个元素先用原生 `f64` 执行 `m = input + weight`，再输出 `m * m`。证明图反向为公开固定表 Lookup → Virtual → Add → 输入和权重 WHIR Terminal。验证方自行持有输入、完整中间值、输出、权重和固定表；Lookup 对每个公开索引核对唯一表值，并把同一点的中间 Claim 经 Virtual 交给 Add。它不是私有 Lookup、零知识证明或一般浮点计算证明。

`commit()` 用 WHIR 分别承诺权重和含 padding 的固定表；验证方重新承诺自身的权重和表并比较根。固定表长 256，索引 0–14 表示平方，15–255 是不可查询的零 padding。表内容与公开中间值、输出在图挑战之前绑定；权重的求值用同一根的 WHIR opening 验证。静态根的发布和生产安全参数仍未定义。

`prove()` 先执行一次真正的原生浮点前向，捕获输入和中间加法结果，并使用同次实际输出；之后将这些边界转换为证明输入。证明 Compute 的这些节点已有 Hint，不覆盖或重新运行整模型；Add 的随机点求值、输入动态承诺与 opening 属于证明所需计算。Hint 本身不能证明其来源，完整图关系和同一中间 Claim 仍由验证器检查。

本例只接受输入及权重在 `[0, 7/4]` 的四分之一网格，乘 4 精确转整数；原生中间最大 `14/4`，平方输出乘 16 得整数最大 196。运算和值均恰好为二进制表示，所有整数远小于 Goldilocks 模数；量化残差为零，不发生环绕。证明轨迹转换和验证拒绝不在网格、超范围或无效 padding 的值；原生推理只检查形状与有限性。不实现一般浮点舍入、误差界、负数、私有数据或通用范围证明。

示例使用统一 Model benchmark，分别记录静态承诺、独立原生推理、排除原生推理的证明时间、完整验证时间。独立 inference 与 prove 内 inference 是两次独立调用，每次 prove 内只有一次原生前向；验证者重新承诺静态表和权重的工作计入 verify。参数为版本 1、8 变量、32-bit 测试参数及 10-bit PoW，不是生产安全参数。

```sh
cargo run -p zkie-poc-mul --example native_linear_lookup --locked --offline
cargo run -p zkie-poc-mul --example native_linear_lookup --locked --offline -- --node-logs
```

`--node-logs` 可选输出节点类型、阶段、派发耗时和成败，不输出 witness；Compute 的日志表示派发，已有 Hint 时该节点不会重新计算。图当前固定为本例形状，未覆盖任意模型、多 Token、私有 Lookup、生产承诺发布及通用数值语义。
