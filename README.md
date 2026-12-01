# 推箱子回放中的首次无解步骤定位
当前原型包含数据生成器、标注验证器和逐帧标注浏览器。每个关卡有一个玩家、一个箱子和一个目标。回放包含初始画面和六个合法动作。标签 1–6 表示首次无解动作，0 表示全程仍可解。未完成关卡也可能仍有解。

## 复现
使用 Python 3.10 和 Pillow 10.2.0。在项目目录执行：
```sh
python generate.py
python verify.py
python -m http.server 8000 --bind 127.0.0.1
```
浏览器打开 http://127.0.0.1:8000 。随机种子为 3090，生成 60 个不同墙体布局。按布局划分训练、验证和测试，各划分均有一半回放全程可解。生成器逆向遍历状态图得到精确标签，验证器用正向搜索复核。每个样本有七张 896×896 PNG 和一份 GIF。

## 实验记录
结构化输入的墙角规则在测试集精确定位 8/12。它仅检测箱子被两面垂直墙体夹住的情形。模型评估时只输入图像和问题，隐藏样本编号、文件名、状态及求解器标注。测试集较小，现有结果仅供管线验证。

## 后续实验
以同一开源视觉语言模型对比零样本与 LoRA 指令微调。分开评估单图可解性、多图状态变化和视频首次无解步骤，记录逐题输出、显存和延迟。在最终报告中单列规则基线及视觉模型成绩。

## 视觉模型基线复现

使用 Python 3.10 和支持 BF16 的 CUDA GPU。以下命令生成固定的 240 个合成关卡，其中 160 个训练、40 个验证、40 个测试。旋转或镜像等价的布局不会重复出现，新关卡的布局也与原型数据隔离。测试集留给最终评估。

```sh
python3.10 -m venv .venv-vlm
. .venv-vlm/bin/activate
python -m pip install -r requirements-vlm.txt
python generate.py
python benchmark_data.py generate
python benchmark_data.py verify
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct \
  --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --local-dir .model
python experiment.py baseline --output runs/validation
python experiment.py lora-step --output runs/seven-frame-step
```

验证集评估包括 896 像素单图可解性、560 像素双图移箱方向、392 像素七帧视频首次无解步号，以及单图棋子坐标诊断。视频输入解码 GIF 中的七个实际画面，按原顺序和时间间隔送入模型。运行目录要使用新的路径。每个运行保留配置指纹、耗时和显存峰值，基线另存逐题预测，训练步验证回答参与损失且 LoRA 权重发生更新。

## 第一周实验结果

[验证集指标](results/week1/validation/metrics.json) · [逐题预测](results/week1/validation/predictions.jsonl) · [七帧 LoRA 训练步](results/week1/seven-frame-step/metrics.json) · [七帧回放样例](results/week1/example-replay.png)
