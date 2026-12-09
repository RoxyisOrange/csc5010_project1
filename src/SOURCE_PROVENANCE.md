# CBOW 上游源码记录

- 上游仓库：[HIT-SCIR/plm-nlp-code](https://github.com/HIT-SCIR/plm-nlp-code)
- Git commit：`38be3678a73e9f3966bc1b588b7f22b8e0040eec`（main 分支，提交时间 2025-03-15 15:50:44 +0800）
- 获取日期：2026-12-08
- 授权：上游根目录的 Apache License 2.0 全文已原样保存在本目录 [LICENSE](LICENSE)。该 commit 的仓库根目录没有 NOTICE 文件；下列三个 Python 源文件没有独立版权声明，文件内容及原有注释均未改动。

| 本地文件 | 上游路径 | SHA-256 |
| --- | --- | --- |
| [cbow.py](cbow.py) | chp5/cbow.py | `1ae0432ac8092b2c3a5ae7f2ce4f4edfd30e40d7218facdc264ff72aeb24a02f` |
| [utils.py](utils.py) | chp5/utils.py | `302f9166d021ebfe622977841f9d8aad6090635c338b541a3d5488b97c145d53` |
| [vocab.py](vocab.py) | chp5/vocab.py | `b5b7459aa89bb5e1cb2b4a8f9e8b0fa47042106651ba8b24c52f6ba159e531d8` |
| [LICENSE](LICENSE) | LICENSE | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |

`cbow.py → utils.py → vocab.py` 是本次训练所需的本地文件依赖链。上游 chp5 的其他模型文件及示例评估文件不属于该训练链，未复制。上述四个文件均已与该 commit 的检出文件逐字节比较一致；本记录文件由本项目新建，不属于上游源码。

## 本项目 MPS 适配版本

[cbow_mps.py](cbow_mps.py) 基于上表所列同一 commit 的 `chp5/cbow.py`，供 Step 6 正式训练使用，不是上游原样文件。其 SHA-256 为 `2473c4e033e7674177a02a6a1204f1032dfde02d1e1a97b5b8a86607f9951260`。与原样 [cbow.py](cbow.py) 相比，改动仅有：显式选择 MPS、每轮结束时同步 MPS 以记录完成后的 Loss 和耗时、保存前将 embedding 权重一次性转到 CPU。原样 `utils.py`、`vocab.py`、`LICENSE` 不变；精确差异和原因见 [source_changes.md](../outputs/formal_training/source_changes.md)。
