# 正式训练的 MPS 适配差异

- 上游：HIT-SCIR/plm-nlp-code，commit `38be3678a73e9f3966bc1b588b7f22b8e0040eec`；原样文件为 [src/cbow.py](../../src/cbow.py)，SHA-256 `1ae0432ac8092b2c3a5ae7f2ce4f4edfd30e40d7218facdc264ff72aeb24a02f`。
- 正式训练文件：[src/cbow_mps.py](../../src/cbow_mps.py)，SHA-256 `2473c4e033e7674177a02a6a1204f1032dfde02d1e1a97b5b8a86607f9951260`。
- `num_epoch` 保持原始 **10**。原源码与适配版均未设置随机种子；训练从随机初始化模型开始，不读取任何已有 `.vec` 文件。

完整代码差异只有以下三处：

```diff
-device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
+device = torch.device('mps')

         total_loss += loss.item()
+    torch.mps.synchronize()
     print(f"Loss: {total_loss:.2f}")

-save_pretrained(vocab, model.embeddings.weight.data, "cbow.vec")
+save_pretrained(vocab, model.embeddings.weight.data.cpu(), "cbow.vec")
```

1. **设备选择：** 显式选择 MPS，设备不可用会报错，不会静默改用 CPU。运行脚本设置 `PYTORCH_ENABLE_MPS_FALLBACK=0`。
2. **每轮计时边界：** 在打印该轮 Loss 前同步 MPS，确保该轮已排队的 GPU 计算结束；不调整梯度、权重或超参数。
3. **向量保存：** 在调用原样 `save_pretrained()` 前一次性将 embedding 权重转至 CPU。先前 MPS 冒烟测试直接逐元素格式化 MPS 张量，训练循环约 59 秒、端到端 501.73 秒；该转换避免约 2 百万个标量的逐次设备同步。原保存函数、文件格式、四位小数精度均未改动；最小保存及原加载函数验证见 [preflight.log](preflight.log)。

模型类、Reuters 加载、小写预处理、样本生成、词表、batch、Loss、反传、Adam 更新以及默认 64 维、左右各 2 词、batch 1024、学习率 0.001、最小词频 1 均与上游相同。[src/utils.py](../../src/utils.py) 与 [src/vocab.py](../../src/vocab.py) 未改动。
