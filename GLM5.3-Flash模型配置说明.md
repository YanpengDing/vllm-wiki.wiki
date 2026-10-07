# 更新说明

2026年10月7日：version 0.1,初始化

# 常用测试信息

## 权重地址

- 蓝区：/mnt/share/weights/
- 绿区：80网段：/mnt/share/t00881597/GLM-5.3-Flash-W8A8-0916/
- 绿区：老权重：/mnt/share/w00936111/GLM-5.3-Flash-0day-A3-0903/GLM-5.3-Flash-0day-A3-0903

## 镜像地址

- 每日版本：[vLLM Ascend 26.2.0.daily | CMC](https://cmc-szv.clouddragon.huawei.com/cmcversion/index/componentVersionView?deltaId=15220407716545920&isSelect=Inner)
- 转测版本：以B090为例：[vLLM Ascend 26.2.0.B090 | CMC](https://cmc-szv.clouddragon.huawei.com/cmcversion/index/componentVersionView?deltaId=15502589794714240&isSelect=Software)
- 蓝区每日版本：[ascend/vllm-ascend · Quay](https://quay.io/repository/ascend/vllm-ascend?tab=tags)，使用nju更快，例如：
  ```
  docker pull quay.nju.edu.cn/ascend/vllm-ascend:v0.26.0rc1-a3
  docker pull quay.nju.edu.cn/ascend/vllm-ascend:glm5.2-openeuler
  ```

# 配置

## 混部

### 1M[c8+共享专家多流]

```bash
#!/usr/bin/env bash
source /root/.bashrc
set -e
MODEL_PATH="/mnt/share/w00936111/GLM-5.3-Flash-0day-A3-0903/GLM-5.3-Flash-0day-A3-0903"
test -d "$MODEL_PATH"
export VLLM_VERSION=0.30.0
export VLLM_USE_V2_MODEL_RUNNER=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1000
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600
exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 8077 \
  --max-model-len 1048576 \
  --data-parallel-size 16 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --quantization ascend \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 32 \
  --max-num-batched-tokens 4096 \
  --trust-remote-code \
  --gpu-memory-utilization 0.93 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
  --additional_config '{"multistream_overlap_shared_expert": true}'
```

### 128K[c8+共享专家多流]

```bash
#!/usr/bin/env bash
source /root/.bashrc
set -e
MODEL_PATH="/mnt/share/w00936111/GLM-5.3-Flash-0day-A3-0903/GLM-5.3-Flash-0day-A3-0903"
test -d "$MODEL_PATH"
export VLLM_VERSION=0.30.0
export VLLM_USE_V2_MODEL_RUNNER=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1000
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600
exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 8077 \
  --no-enable-prefix-caching \
  --max-model-len 133120 \
  --data-parallel-size 16 \
  --tensor-parallel-size 1 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --quantization ascend \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
  --additional_config '{"multistream_overlap_shared_expert": true}'
```

## 4 PD 分离部署

### 4.1 部署拓扑与准备

本示例使用两台 Atlas 800 A3 服务器，每台提供 16 个逻辑设备。Prefill 节点采用 DP2/TP8，Decode 节点采用 DP16/TP1。`MooncakeConnectorV2` 在两个角色之间传输缓存，代理提供统一请求入口。

| 角色 | 本地 DP rank 数量 | TP 规模 | 使用的逻辑设备数 | API 端口 |
| --- | --- | --- | --- | --- |
| Prefill | 2 | 8 | 16 | `9081–9082` |
| Decode | 16 | 1 | 16 | `9900–9915` |
| PD 代理 | 不适用 | 不适用 | 不占用模型设备 | `8081` |

本示例为了使用全部设备，令本地 DP 数量乘以 TP 规模等于 16。一般部署只需不超过可用设备数量；多节点部署还需区分全局 DP 规模和本地 DP 数量。

启动前完成以下准备：

1. 在两端确认软件版本、模型配置、tokenizer、量化方式、KV dtype、最大长度和 MTP 配置相互兼容。
2. 检查容器设备映射及模型目录挂载。以下设备编号 `0–15` 是当前容器可使用的逻辑设备编号。
3. 确认两端 IP 和网卡对应关系，以及代理到各 API、两端通信网络的可达性。多网卡环境需确认 vLLM 实际选择的通信地址，必要时在运行前设置 `VLLM_HOST_IP`。
4. 确认 API、DP RPC 和 Mooncake 使用的端口可用。`kv_port` 是基础端口，多个 rank 会派生端口；Mooncake TransferEngine 还可能使用额外 RPC 端口，应结合镜像实现和启动日志配置网络。
5. 本文实验室 HCCS 配置仅适用于具备相应 HCCS 互联的拓扑，具体条件见第 6 节。

环境示例仅用于说明变量含义，需在各角色脚本中填写当前节点的真实值：

```bash
LOCAL_IP="192.168.13.167"
NIC_NAME="enp8s0f4u1"
MODEL_PATH="/mnt/share/weights_eco_tech/GLM-5.3-Flash-w8a8-requant-20260917"
```

可选的性能采集目录：

```bash
export PROFILE_DIR="/mnt/share/d00843668"
mkdir -p "$PROFILE_DIR"
```

仅设置目录不会启用 profiler。需要采集时，在相应服务脚本的 `exec vllm serve` 命令内添加 `--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROFILE_DIR\",\"torch_profiler_with_stack\":false}"`，并按照当前版本的 profiler 接口控制采集开始和结束。

### 4.2 准备 DP 启动器

在两个节点上，将以下脚本保存为 `launch_online_dp.py`。该脚本保留原文的 `multiprocessing` 启动方式，为每个本地 DP rank 启动一个 vLLM 进程，并按 TP 规模分配从 0 开始的连续设备编号。

```python

import argparse
import multiprocessing
import subprocess

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", default="./run_p.sh")
    parser.add_argument("--dp-size", type=int, required=True)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--dp-size-local", type=int, default=-1)
    parser.add_argument("--dp-rank-start", type=int, default=0)
    parser.add_argument("--dp-address", required=True)
    parser.add_argument("--dp-rpc-port", default="12325")
    parser.add_argument("--vllm-start-port", type=int, default=8000)
    args = parser.parse_args()
    if args.dp_size_local == -1:
        args.dp_size_local = args.dp_size
    return args

def run(args, devices, port, dp_rank):
    subprocess.run(
        [
            "bash",
            args.template,
            devices,
            str(port),
            str(args.dp_size),
            str(dp_rank),
            args.dp_address,
            args.dp_rpc_port,
            str(args.tp_size),
        ],
        check=True,
    )

if __name__ == "__main__":
    args = parse_args()
    processes = []
    for i in range(args.dp_size_local):
        devices = ",".join(
            str(device)
            for device in range(
                i * args.tp_size,
                (i + 1) * args.tp_size,
            )
        )
        process = multiprocessing.Process(
            target=run,
            args=(
                args,
                devices,
                args.vllm_start_port + i,
                args.dp_rank_start + i,
            ),
        )
        processes.append(process)
        process.start()
    for process in processes:
        process.join()

```

| 参数 | 说明 |
| --- | --- |
| `--template` | 服务脚本路径。Prefill 使用 `run_p.sh`，Decode 使用 `run_d.sh`。 |
| `--dp-size` | 当前角色节点组的全局 DP 规模。P、D 分别组成自己的 DP 组。 |
| `--tp-size` | 每个 DP rank 使用的逻辑设备数量，默认为 `1`。 |
| `--dp-size-local` | 当前节点启动的 DP rank 数量；省略时等于 `--dp-size`。 |
| `--dp-rank-start` | 当前节点的起始全局 DP rank，默认为 `0`。 |
| `--dp-address` | 当前角色 DP 组的协调地址；本示例分别为 P、D 节点 IP。 |
| `--dp-rpc-port` | 当前角色的 DP RPC 协调端口；此启动器默认为 `12325`。 |
| `--vllm-start-port` | 本地第一个 API 端口，后续本地 rank 逐一递增。 |

运行前用 `npu-smi info` 确认设备编号和数量可用。两节点示例的 `--dp-size-local` 和 `--dp-rank-start` 可省略。

### 4.3 启动 Prefill 节点

保存为 `run_p.sh`，替换 `LOCAL_IP`、`NIC_NAME` 和 `MODEL_PATH`。脚本由启动器传入 7 个位置参数，无需单独执行。

```bash

#!/usr/bin/env bash
# 用法：bash run_p.sh <visible_devices> <http_port> <dp_size> \
# <dp_rank> <dp_address> <rpc_port> <tp_size>
# This A3 supernode uses HCCS; its device RoCE ports are down.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

LOCAL_IP="<PREFILL_NODE_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH="<YOUR_MODEL_PATH>"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=0
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES="$1"

exec vllm serve "$MODEL_PATH" \
--host 0.0.0.0 \
--port "$2" \
--data-parallel-size "$3" \
--data-parallel-rank "$4" \
--data-parallel-address "$5" \
--data-parallel-rpc-port "$6" \
--tensor-parallel-size "$7" \
--enable-expert-parallel \
--seed 1024 \
--served-model-name glm \
--safetensors-load-strategy prefetch \
--max-num-seqs 32 \
--max-model-len 133120 \
--max-num-batched-tokens 8192 \
--trust-remote-code \
--quantization ascend \
--limit-mm-per-prompt '{"image": 1, "video": 0}' \
--gpu-memory-utilization 0.92 \
--tool-call-parser glm47 \
--reasoning-parser glm45 \
--enable-auto-tool-choice \
--kv-cache-dtype int8 \
--attention_config.indexer_kv_dtype int8 \
--speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
--additional_config '{"enable_cpu_binding":"True","multistream_overlap_shared_expert": true,"enable_flashcomm1":true,"enable_fused_mc2":1}' \
--kv-transfer-config \
'{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer", "kv_port": "36680"}'

```

在 Prefill 节点、脚本所在目录执行：

```bash

python launch_online_dp.py \
--template ./run_p.sh \
--dp-size 2 \
--tp-size 8 \
--dp-address "<PREFILL_NODE_IP>" \
--vllm-start-port 9081

```

启动器为 DP rank 0 分配设备 `0–7`、端口 `9081`，为 DP rank 1 分配设备 `8–15`、端口 `9082`。

### 4.4 启动 Decode 节点

保存为 `run_d.sh`，替换对应节点的 IP、网卡和权重路径。Decode 对目标模型使用 `FULL_DECODE_ONLY` 图模式，FlashComm1 默认保持关闭。

```bash

#!/usr/bin/env bash

# 用法与 run_p.sh 相同。

LOCAL_IP="<DECODE_NODE_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH="<YOUR_MODEL_PATH>"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=0
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES="$1"

exec vllm serve "$MODEL_PATH" \
--host 0.0.0.0 \
--port "$2" \
--data-parallel-size "$3" \
--data-parallel-rank "$4" \
--data-parallel-address "$5" \
--data-parallel-rpc-port "$6" \
--tensor-parallel-size "$7" \
--enable-expert-parallel \
--seed 1024 \
--served-model-name glm \
--safetensors-load-strategy prefetch \
--max-num-seqs 10 \
--max-model-len 133120 \
--max-num-batched-tokens 60 \
--trust-remote-code \
--quantization ascend \
--limit-mm-per-prompt '{"image": 1, "video": 0}' \
--gpu-memory-utilization 0.92 \
--tool-call-parser glm47 \
--reasoning-parser glm45 \
--enable-auto-tool-choice \
--kv-cache-dtype int8 \
--attention_config.indexer_kv_dtype int8 \
--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
--speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
--additional_config '{"multistream_overlap_shared_expert": true, "ascend_compilation_config": {"enable_static_kernel": true}}' \
--kv-transfer-config \
'{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "kv_port": "36580"}'

```

在 Decode 节点、脚本所在目录执行：

```bash

python launch_online_dp.py \
--template ./run_d.sh \
--dp-size 16 \
--tp-size 1 \
--dp-address "<DECODE_NODE_IP>" \
--vllm-start-port 9900

```

启动器分别为 DP rank `0–15` 分配一个逻辑设备，API 端口为 `9900–9915`。

### 4.5 启动 PD 代理

所有 P、D 引擎通过健康检查后，在 Prefill 容器的另一个终端启动代理。保存以下脚本为 `run_proxy.sh`，替换 P、D IP，并确认代理脚本实际路径。

代理采用仓库中的[负载均衡示例](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)，监听端口 `8081`。代理脚本应与当前服务端软件版本匹配。

```bash

#!/usr/bin/env bash

P_IP="${P_IP:-<PREFILL_NODE_IP>}"
P_N=${P_N:-2}
P_PORT0=${P_PORT0:-9081}
D_IP="${D_IP:-<DECODE_NODE_IP>}"
D_N=${D_N:-16}
D_PORT0=${D_PORT0:-9900}

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
--host 0.0.0.0 \
--port 8081 \
--prefiller-hosts $(printf "$P_IP %.0s" $(seq 1 "$P_N")) \
--prefiller-ports $(seq "$P_PORT0" $((P_PORT0 + P_N - 1))) \
--decoder-hosts $(printf "$D_IP %.0s" $(seq 1 "$D_N")) \
--decoder-ports $(seq "$D_PORT0" $((D_PORT0 + D_N - 1)))

```

### 4.6 关键参数说明

| 配置项 | Prefill | Decode |
| --- | --- | --- |
| DP/TP | DP2/TP8 | DP16/TP1 |
| 最大序列长度 | `133120` | `133120` |
| `max-num-seqs` | `32` | `10` |
| `max-num-batched-tokens` | `8192` | `60` |
| 目标模型执行模式 | `--enforce-eager` | `FULL_DECODE_ONLY` |
| MTP | 5 个推测 token，草稿模型 eager | 5 个推测 token，草稿模型 eager |
| KV/indexer KV dtype | `int8` / `int8` | `int8` / `int8` |
| FlashComm1 | 启用 | 默认关闭 |
| CPU 绑定 | 显式启用 | 默认启用 |
| Fused MC2 | `enable_fused_mc2: 1` | 未显式设置 |
| 共享专家多流 | 未显式启用 | `multistream_overlap_shared_expert: true` |
| 静态内核 | 未显式启用 | `enable_static_kernel: true` |
| KV 角色 | `kv_producer` | `kv_consumer` |
| KV 基础端口 | `36680` | `36580` |

- P、D 的 DP 组相互独立。本示例运行于不同主机，可复用启动器的 RPC 端口 `12325`；同一主机上运行多组服务时，应避免端口冲突。
- 保留原脚本中的字符串端口和 `"enable_cpu_binding":"True"` 写法。若实际镜像报参数类型错误，再将端口改为 JSON 数字、布尔值改为 `true`；这些类型规范化不作为本次脚本改动。
- 主模型的 `--enforce-eager` 与 `speculative-config` 内的 `enforce_eager` 作用范围不同；后者只控制 MTP 草稿模型。
- `max-model-len` 是单个序列的长度上限；`max-num-batched-tokens` 是每次调度的 token 预算，两者含义不同。Decode 的 `60` 保留原 MTP5 调优值，调整并发或推测 token 数量后需重新验证。
- `gpu-memory-utilization` 沿用 vLLM CLI 的参数名称，在 Ascend 后端用于设备内存预算。原有 `0.92/0.93` 数值是本方案配置，需结合实际可用内存调整。
- `HCCL_IF_IP` 和 socket 网卡变量需指向与本节点地址匹配的网络。多网卡环境若 vLLM 自动选错地址，可在运行前设置 `VLLM_HOST_IP`。HTTP 可达不代表设备数据传输链路可用。

# 常见问题

## 实验室PD分离环境kv传输不通

ROCE端口down，需要配置

```
# This A3 supernode uses HCCS; its device RoCE ports are down.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
```

# Bugfix

## 配置C8后出错

- 范围：0930~1006每日版本以及B090及之前版本
- 解决方案：合入PR：https://github.com/vllm-project/vllm-ascend/pull/17922
- [补丁下载路径](https://clouddrive.huawei.com/p/6d7ab36f24fa3667fe3fdf88940a9d47)
- 打补丁方法

```
PATCH=/tmp/pr17922-glm-c8-block-alignment.patch
PKG_ROOT=$(python3 -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("vllm_ascend").origin).parent.parent)')
cd "$PKG_ROOT"

git apply --check --include='vllm_ascend/platform.py' "$PATCH"
git apply --include='vllm_ascend/platform.py' "$PATCH"
```
