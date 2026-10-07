
# 更新说明

2026年10月7日：version 0.1,初始化

# 混部

## 1M[基础参数]

```
source /root/.bashrc

export VLLM_VERSION=0.30.0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1000
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600

exec vllm serve /mnt/share/w00936111/GLM-5.3-Flash-0day-A3-0903/GLM-5.3-Flash-0day-A3-0903 \
  --host 0.0.0.0 \
  --port 8077 \
  --no-enable-prefix-caching \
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
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":true}' \
  --additional_config '{"multistream_overlap_shared_expert": true}'
```

## 128K[基础参数]

```
source /root/.bashrc

export VLLM_VERSION=0.30.0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1000
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600

exec vllm serve /mnt/share/w00936111/GLM-5.3-Flash-0day-A3-0903/GLM-5.3-Flash-0day-A3-0903 \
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
 --max-num-batched-tokens 8192\
 --trust-remote-code \
 --gpu-memory-utilization 0.92 \
 --limit-mm-per-prompt '{"image": 1, "video": 0}' \
 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
 --speculative-config '{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":true}' \
 --additional_config '{"multistream_overlap_shared_expert": true}'
```

## 128K[C8]

vllm serve增加如下参数

```
--kv-cache-dtype int8 \
--attention_config.indexer_kv_dtype int8 \
```

# PD分离配

This example uses two Atlas 800 A3 servers. The Prefill node runs two
DP ranks with TP8 (DP2/TP8), and the Decode node runs sixteen DP ranks
with TP1 (DP16/TP1). Both layouts consume all 16 logical devices on their
respective servers. `MooncakeConnectorV2` transfers KV cache from the
Prefill engines to the Decode engines.

Before starting the services, replace `LOCAL_IP`, `NIC_NAME`, and
`MODEL_PATH` in the following scripts with values for the deployment
environment.
典型的：
PROFILE_DIR="/mnt/share/d00843668"
mkdir -p "$PROFILE_DIR"
#LOCAL_IP=192.168.13.167
#NIC_NAME=enp8s0f4u1
#MODEL_PATH=/mnt/share/weights_eco_tech/GLM-5.3-Flash-w8a8-requant-20260917

## 5.2.1 准备 DP 启动器

在两个节点上，将以下脚本保存为 `launch_online_dp.py`。该脚本会将节点上的可见设备分配给本地各个 DP rank（数据并行进程编号），并为每个 rank 启动一个 vLLM 进程。Prefill（预填充）和 Decode（解码）使用同一个启动器，并分别指定对应角色的脚本模板。

```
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

启动器参数如下：

| 参数                    | 说明                                                                                         |
| ------------------------- | ---------------------------------------------------------------------------------------------- |
| `--template`        | 对应角色的服务启动脚本。Prefill 使用`run_p.sh`，Decode 使用`run_d.sh`。              |
| `--dp-size`         | Prefill 或 Decode 节点组内的全局数据并行规模。                                               |
| `--tp-size`         | 每个 DP rank 使用的逻辑设备数量。                                                            |
| `--dp-size-local`   | 当前节点上启动的 DP rank 数量，默认为全局数据并行规模。                                      |
| `--dp-rank-start`   | 分配给当前节点的起始 DP rank，默认为`0`。                                                |
| `--dp-address`      | 用于协调对应 DP 组的 IP 地址。Prefill 使用 Prefill 节点的 IP，Decode 使用 Decode 节点的 IP。 |
| `--dp-rpc-port`     | DP 协调端口。该端口必须未被占用，且在节点组内可访问。                                        |
| `--vllm-start-port` | 起始 API 端口；启动器会为每个本地 DP rank 依次递增端口号。                                   |

## 5.2.2 启动 Prefill 节点

在 Prefill 节点上，将以下脚本保存为 `run_p.sh`。启动器通过位置参数传入可见设备、API 端口、DP 配置以及 TP 规模。

```
#!/usr/bin/env bash
# 用法：bash run_p.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size>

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
  --enforce-eager \
  --quantization ascend \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --gpu-memory-utilization 0.92 \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --enable-auto-tool-choice \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
  --additional_config '{"enable_cpu_binding":"True","enable_flashcomm1":true,"enable_fused_mc2":1}' \
  --kv-transfer-config \
  '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer", "kv_port": "36680"}' 
  
#--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROFILE_DIR\",\"torch_profiler_with_stack\":false}" \

```

启动两个 Prefill 引擎，采用 DP2/TP8 配置。`--dp-address` 设置为 Prefill 节点的 IP。启动器分配的 API 端口为 `9081-9082`。

```
python launch_online_dp.py \
  --template ./run_p.sh \
  --dp-size 2 \
  --tp-size 8 \
  --dp-address "<PREFILL_NODE_IP>" \
  --vllm-start-port 9081
```

## 5.2.3 启动 Decode 节点

在 Decode 节点上，将以下脚本保存为 `run_d.sh`。Decode 为目标模型使用 `FULL_DECODE_ONLY` 图模式。FlashComm1 默认保持关闭。

```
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
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
  --additional_config '{"multistream_overlap_shared_expert": true, "ascend_compilation_config": {"enable_static_kernel": true}}' \
  --kv-transfer-config \
  '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "kv_port": "36580"}'
```

启动十六个 Decode 引擎，采用 DP16/TP1 配置。`--dp-address` 设置为 Decode 节点的 IP。启动器分配的 API 端口为 `9900-9915`。

```
python launch_online_dp.py \
  --template ./run_d.sh \
  --dp-size 16 \
  --tp-size 1 \
  --dp-address "<DECODE_NODE_IP>" \
  --vllm-start-port 9900
```

## 5.2.4 部署 PD 代理

所有 Prefill 和 Decode 引擎就绪后，在 Prefill 容器中打开另一个终端，启动[负载均衡代理](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)。代理监听 `8081` 端口，将请求分发至端口为 `9081-9082` 的 Prefill 服务端点，然后将解码任务转发至端口为 `9900-9915` 的 Decode 服务端点。

```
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

## 5.2.5 关键参数说明

* `--data-parallel-size` 和 `--tensor-parallel-size` 分别定义数据并行（DP）和张量并行（TP）规模：Prefill 采用 DP2/TP8，Decode 采用 DP16/TP1。在每个 A3 节点上，两者的乘积必须为 16。
* `--data-parallel-address` 和 `--data-parallel-rpc-port` 用于协调同一角色内部的各个 DP rank。Prefill 和 Decode 分别使用各自节点的 IP。由于两个角色运行在不同主机上，因此可以复用默认 RPC 端口 `12325`。
* `--vllm-start-port 9081` 为 Prefill 分配 API 端口 `9081-9082`，`--vllm-start-port 9900` 为 Decode 分配 API 端口 `9900-9915`。代理必须能够访问所有服务端点。
* 两个角色的最大模型长度均为 `133120`，并使用 MTP 推测解码，推测 token 数量为 5。推测解码配置中的 `enforce_eager` 使 MTP 草稿模型保持 eager 执行模式。
* 在这套已验证的配置中，两个角色均通过 `VLLM_USE_V2_MODEL_RUNNER=0` 显式选择 V1 模型执行器。
* Prefill 使用 `--max-num-seqs 32` 和 `--max-num-batched-tokens 8192`；Decode 使用 `--max-num-seqs 10` 和 `--max-num-batched-tokens 60`。应根据目标工作负载，分别调整两个角色的调度器限制。
* `MooncakeConnectorV2` 用于在两个角色之间传输 KV 缓存。Prefill 的 `kv_role` 必须设为 `kv_producer`，Decode 的 `kv_role` 必须设为 `kv_consumer`。两个角色各自的 KV 端口必须在对应主机上可用。
* Prefill 通过 `--enforce-eager` 使目标模型使用 eager 执行模式，并通过 `enable_flashcomm1: true` 显式启用 FlashComm1。Decode 保持 FlashComm1 关闭，并为目标模型使用 `FULL_DECODE_ONLY` 模式。
* `multistream_overlap_shared_expert: true` 使共享专家与路由专家的计算重叠执行。两个角色默认均启用 CPU 绑定；Decode 还通过 `ascend_compilation_config` 启用了静态内核。
* `HCCL_IF_IP` 和所有 socket 网络接口变量必须指向所配置节点 IP 使用的业务网络。主机防火墙必须放行 DP RPC、引擎、Mooncake 和代理使用的端口。
