# MemoPilot · 个人数字大脑

目标是一个可调用本地工具的个人助手。先完成第一件事：随手保存一条记录，关掉程序后还能找回原文和出处。

[从需求分析开始](docs/requirements.md) · [查看第一个程序](memory.py)

## 第一步，先观察

在本目录用 Python 3.10 或更高版本运行。无需安装第三方包。

    python memory.py

演示在内存中写入两个项目的三条记录。5 月 9 日选定了 SQLite，后来又补录了 5 月 6 日的选型计划。观察两次查询的第一条记录，想一想哪一次更适合回答「上次做到哪了」。演示结束数据就消失，不改动个人库。

## 第二步，自己存一条

    python memory.py add "数字大脑" "已选 SQLite" --source "个人开发日志" --on 2026-05-09
    python memory.py add "数字大脑" "计划选择存储方式" --source "早期笔记" --on 2026-05-06
    python memory.py find "数字大脑"
    python memory.py find "数字大脑" --timeline
    python memory.py find "数字大脑" "开发日志"

每条命令都是一次新进程。最后一条能找回正文没有「开发日志」的记录，因为查询也匹配出处。项目名精确匹配，关键词按连续原文匹配，区分大小写。每次最多显示最近十条。出处由你手动填入，可以是笔记标题、章节或链接，程序不会自动访问它。

个人记录首次写入时保存在 data/brain.sqlite3。文件未加密，命令行也可能留下历史记录，请先用非敏感材料练习。不要把个人库随代码分享。

## 第三步，从需求推导表结构

第一张表 records 的每行表示一条主动保存的原文。当前只需一个本地文件和按项目查找的能力，因此选用 Python 自带的 SQLite。

| 用户希望做到 | 字段 | 为什么需要 |
| --- | --- | --- |
| 引用某一条 | id | 内容相同的两条也能区分 |
| 只看这个项目 | project | 隔开不同项目的同名问题 |
| 核实当时说了什么 | content | 留下可核对的文字 |
| 回到原出处 | source | 手动保留链接或笔记位置 |
| 先看最近保存的 | saved_at | 按北京时间保存，包含 +08:00 偏移量，同秒按 id 倒序 |
| 回顾事情发生的先后 | event_date | 用 --on 指定实际日期，未给出就留空 |

按 init → save → find 的顺序看 memory.py。init 建表，save 追加一行，find 只读查询。demo 演示调用顺序，main 把命令行参数传给这些函数。

旧版 UTC 记录只读查询时自动显示为北京时间，首次写入时转换存储格式。手动指定的事件日期保持不变。

## 第四步，验证补录旧笔记的行为

    python -m unittest discover -s tests -v

默认 find 按保存时间倒序。加 --timeline 后按事件日期倒序，日期未知排最后，同一天按保存顺序从新到旧。两种方式都只显示前十条。旧库可以直接读取，首次新增时自动增加事件日期列，不猜测旧笔记的发生日期。测试使用临时数据库。

## 第五步，用自己的话找笔记

只用上面的记录和关键词功能时无需模型。语义检索需要本机运行 Ollama 和中文向量模型。先执行 `ollama list`，仅在列表中缺少模型时执行 `ollama pull shaw/dmeta-embedding-zh:latest`。

    python semantic.py demo

这条命令只用三条模拟笔记。先试着预测「关掉程序也不丢」会命中哪条，再看余弦相似度排名。整句匹配不到时，试试更短的关键词「持久化」。比较的是连续文本匹配和语义检索，不能由这一个问题断定哪种方法整体更好。

如果已经运行第二步的示例，可以在自己的项目里试一次。

    python semantic.py search "数字大脑" "之前选了哪种数据库？" -k 2

1. [memory.find](memory.py) 先按项目名精确过滤。语义检索传入 limit=-1，避免误删较早的记录。
2. [semantic.embed](semantic.py) 把问题和该项目的笔记正文分批交给本机 127.0.0.1:11434 的 Ollama。来源只用于展示。当前模型在本机输出 768 维向量。
3. cosine 用点积除以两个向量长度的乘积。方向越接近分数越高。search 按分数倒序取前 k 条，同分时最新保存的在前。

默认返回 3 条相似记录，即使资料无关也可能返回结果。请核对原文和出处。查询只读，每次重新计算全部候选向量，适合小型短笔记集合。超过模型上下文的长笔记会报错，不会静默截断。测试使用固定向量验证排序，实际模型效果用 demo 单独检查。

## 第六步，验证笔记向量能否跨查询复用

    python vector_index.py demo

先预测三轮要计算几条正文，再看实际输出。演示只用临时数据。第二阶段的 semantic.py 仍可用于比较；第三阶段使用下面的入口，按需写入 data/vectors.sqlite3。

    python vector_index.py search "数字大脑" "之前选了哪种数据库？"
    python vector_index.py search "数字大脑" "哪种方式能保存笔记？"

第二次换了提问方式，但笔记没有变，预期正文重算数为 0。每次仍会通过本机 Ollama 编码问题。[学习笔记与复现实验](docs/vector-index.md) 解释了如何判断缓存有效、为什么按需更新以及如何强制重建。

## 第七步，比较 BM25、向量和混合检索

    python hybrid.py demo
    python hybrid.py search "数字大脑" "SQLite" --mode bm25
    python hybrid.py search "数字大脑" "怎么保存资料？" --mode vector
    python hybrid.py search "数字大脑" "怎么保存资料？" --require SQLite

默认使用混合检索。BM25 模式无需 Ollama，其他模式复用第三阶段的向量缓存。--require 要求正文含有指定的全部词项。先用 demo 看版本号、同义表达和无答案三道题，再对照[第四阶段学习文档](docs/hybrid.md)阅读代码。

## 第八步，比较 RRF 和本地重排

    python ranking.py demo

基础排序沿用 Ollama。启用可选的交叉编码器时，先安装依赖并下载一次模型。已准备好模型的机器可以直接运行最后一行。

    python -m pip install -r requirements-rerank.txt
    python reranker.py
    python ranking.py demo --rerank

[第五阶段学习与实验](docs/ranking.md) 包括手算、命令参数、模拟数据与失败案例。

## 第九步，用同一套题比较五种检索方法

    python evaluate.py
    python -m unittest discover -s tests -v

先按第八步准备好本地重排模型，并确保 Ollama 中的中文向量模型可用。评测只使用 evaluation 里的模拟资料和临时索引，默认把逐题结果写入 data/evaluation.json。详见[评测设计、手算题与本机实验结果](docs/evaluation.md)。

## 留给下一次迭代的问题

检索到答辩时间和教室，能回答老师姓名吗？下一步让本地模型依据引用回答，并在证据不足时明确说明。当前尚未实现自动导入、生成式问答、计划生成或后台自动执行。
