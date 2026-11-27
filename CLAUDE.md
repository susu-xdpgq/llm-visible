# CLAUDE.md — 看得见的大模型

## 是什么
一个中文网页 Demo：12 个能动手玩的模块 + AI 术语表，讲清大模型怎么读、怎么写、怎么学、怎么干活、怎么跑起来。模拟参加黑客松（参照 OpenAI Build Week 教育赛道规则），作品放 GitHub。

## 页面结构（改结构先改这里）
| 章 | 模块（section id） |
|---|---|
| 一、读 | ① 词元 `token` · ② 向量 `embed` · ③ 注意力 `attn` |
| 二、写 | ④ 温度 `temp` · ⑤ 上下文 `ctx` · ⑥ RAG `rag` |
| 三、学 | ⑦ 训练 `train` · ⑧ 三阶段 `stages` |
| 四、干活 | ⑨ Agent `agent` · ⑩ 多模态 `mm` |
| 五、跑起来 | ⑪ 显存 `vram` · ⑫ 成本 `cost` |
| 附 | 术语表 `glossary`（数据在脚本里的 `G` 数组，第 5 列是对应模块 id） |

加模块时同步改：顶部导航 `.navin`、术语表里的 `NUM` 编号映射、README 的模块表。

## 约定
- 纯前端、无构建：`index.html` 是唯一入口，所有 CSS/JS 都内联在里面，不拆文件（预览面板和直接双击打开时读不到旁边的文件）。可直接用 GitHub Pages 部署，也能打成 ZIP（≤20 MB，根目录有 `index.html`）。
- 每个新模块的 JS 包在自己的 `(() => { … })()` 里，避免变量名冲突；共用 `$`、`esc`、`cssVar`、`hiDPI`。
- `vendor/`：第三方库和分词器文件，下载后原样存放，不手改；来源写在 README。
- `index.html` 里 `/*@EMB*/…/*@EMB-END*/` 之间是生成的向量数据，不手改。改句子/资料/问题 → 改 `scripts/build-embeddings.mjs` → `npm run build:data`（自动注入；`node_modules/` 不入库）。
- ⑥ RAG 的回答里引用的段落编号必须在检索前 2 名里；改了资料或问题后重新核对。
- 每个模块底部的 note 必须写清哪部分是真实计算、哪部分是示意；真实计算（分词、softmax、Top-p、训练、量化、费用公式）不能用假数据冒充。
- 页面要在手机上能用（375 宽不横向溢出）和深色模式下看得清。

## 验证
```bash
python3 -m http.server 8766
```
打开 http://127.0.0.1:8766 ，12 个模块都要能交互，控制台无报错；直接打开 `index.html` 时除 ① 分词器外都要能用。
