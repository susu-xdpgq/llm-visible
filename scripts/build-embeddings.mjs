// 用真实的中文向量模型（bge-base-zh-v1.5）预先算好页面要用的数据 → 注入 index.html 的 /*@EMB*/ 标记处
// 运行：npm install && npm run build:data
import { pipeline } from '@huggingface/transformers';
import { readFileSync, writeFileSync } from 'node:fs';

const MODEL = 'Xenova/bge-base-zh-v1.5';
// bge 官方建议：检索时给"问题"加这句前缀，"文档"不加
const QUERY_PREFIX = '为这个句子生成表示以用于检索相关文章：';

// ④ 向量地图：每句带一个分组，用于上色
const SENTENCES = [
  ['我饿了，想吃点东西', '吃喝'],
  ['中午去吃火锅吧', '吃喝'],
  ['这家店的牛肉面很好吃', '吃喝'],
  ['苹果很甜，我每天吃一个', '吃喝'],
  ['今天外面在下大雨', '天气'],
  ['明天降温，记得多穿点', '天气'],
  ['天气预报说周末是晴天', '天气'],
  ['我喜欢下雨天', '天气'],
  ['我不喜欢下雨天', '天气'],
  ['这段代码有个 bug', '编程'],
  ['Python 的列表怎么排序', '编程'],
  ['服务器又宕机了', '编程'],
  ['今天心情特别好', '心情'],
  ['我有点难过，不想说话', '心情'],
  ['考试通过了，太开心了', '心情'],
  ['苹果发布了新款手机', '手机'],
  ['这款手机的电池很耐用', '手机'],
  ['手机屏幕摔碎了', '手机'],
];

// ⑤ RAG：一份虚构的健身房会员须知，切成 6 段
const DOCS = [
  '营业时间：周一至周五 6:30–23:00，周末及法定节假日 8:00–22:00。春节期间闭馆 7 天，具体日期提前在门店公告。',
  '会员卡转让：年卡可以转让一次，需双方本人携带身份证到前台办理，收取 200 元手续费；月卡和次卡不可转让。',
  '冻结（停卡）：年卡每年可申请冻结一次，最长 60 天，冻结期间不计入有效期；需提前 3 天在小程序申请。',
  '退款：开卡 7 天内且未使用过任何服务，可全额退款；超过 7 天不予退款，可按转让规则把卡转给他人。',
  '私教课：按节购买，单节 300 元，一次购买 20 节以上打 8 折；需提前 24 小时预约，迟到超过 15 分钟视为已上课。',
  '储物柜与淋浴：储物柜当天有效，闭馆前需清空，过夜物品会被清理；淋浴间提供洗发水和沐浴露，毛巾需自带或 5 元租用。',
];
const QUESTIONS = ['会员卡能转给朋友吗？', '我办卡第 10 天了，还能退吗？', '春节期间开门吗？'];

const embed = await pipeline('feature-extraction', MODEL, { dtype: 'fp32' });
const vec = async texts => (await embed(texts, { pooling: 'cls', normalize: true })).tolist();
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const r3 = x => Math.round(x * 1000) / 1000;

// ---- ④ 相似度矩阵 + t-SNE 降到二维（保证原本相近的句子在图上也挨着）----
const sv = await vec(SENTENCES.map(s => s[0]));
const sim = sv.map(a => sv.map(b => r3(dot(a, b))));
const dim = sv[0].length;

function tsne(sim, perplexity = 4, iters = 1500) {
  const n = sim.length, D = sim.map(r => r.map(v => (1 - v) ** 2));
  // 每个点二分查找 beta，使条件分布的困惑度 = perplexity
  const Pc = D.map((row, i) => {
    let lo = 0, hi = Infinity, beta = 1, p = [];
    for (let t = 0; t < 60; t++) {
      p = row.map((d, j) => (j === i ? 0 : Math.exp(-d * beta)));
      const sum = p.reduce((a, b) => a + b, 0) || 1e-12;
      p = p.map(x => x / sum);
      const H = -p.reduce((a, x) => a + (x > 1e-12 ? x * Math.log(x) : 0), 0);
      if (H > Math.log(perplexity)) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; }
      else { hi = beta; beta = (beta + lo) / 2; }
    }
    return p;
  });
  const Pm = Pc.map((r, i) => r.map((v, j) => Math.max((v + Pc[j][i]) / (2 * n), 1e-12)));
  // 确定性初始化：小圆周，保证每次构建结果一样
  let Y = Array.from({ length: n }, (_, i) => [Math.cos(i * 2.4) * 1e-2, Math.sin(i * 2.4) * 1e-2]);
  let V = Y.map(() => [0, 0]);
  for (let it = 0; it < iters; it++) {
    const ex = it < 250 ? 4 : 1, mom = it < 250 ? 0.5 : 0.8, lr = 10;
    const W = Y.map(a => Y.map(b => 1 / (1 + (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)));
    let Z = 0; W.forEach((r, i) => r.forEach((w, j) => { if (i !== j) Z += w; }));
    Y.forEach((yi, i) => {
      let g0 = 0, g1 = 0;
      Y.forEach((yj, j) => { if (i === j) return;
        const f = 4 * (ex * Pm[i][j] - W[i][j] / Z) * W[i][j];
        g0 += f * (yi[0] - yj[0]); g1 += f * (yi[1] - yj[1]); });
      V[i] = [mom * V[i][0] - lr * g0, mom * V[i][1] - lr * g1];
    });
    Y = Y.map((y, i) => [y[0] + V[i][0], y[1] + V[i][1]]);
  }
  return Y;
}
const xy = tsne(sim);
const norm = k => { const v = xy.map(p => p[k]); const lo = Math.min(...v), hi = Math.max(...v); return v.map(x => r3((x - lo) / (hi - lo))); };
const nx = norm(0), ny = norm(1);

// ---- ⑤ 问题和文档段的相似度 ----
const dv = await vec(DOCS);
const qv = await vec(QUESTIONS.map(q => QUERY_PREFIX + q));
const qdSim = qv.map(q => dv.map(d => r3(dot(q, d))));

// 直接注入 index.html：页面被当作本地文件/快照打开时，读不到旁边的数据文件
const data = JSON.stringify({
  model: MODEL,
  dim,
  sentences: SENTENCES.map(([text, group], i) => ({ text, group, x: nx[i], y: ny[i] })),
  sim,
  docs: DOCS,
  questions: QUESTIONS,
  qdSim,
});
const html = readFileSync('index.html', 'utf8');
const re = /\/\*@EMB\*\/[\s\S]*?\/\*@EMB-END\*\//;
if (!re.test(html)) throw new Error('index.html 里找不到 /*@EMB*/ 标记');
writeFileSync('index.html', html.replace(re, () => `/*@EMB*/window.EMB = ${data};/*@EMB-END*/`));

console.log('dim', dim);
QUESTIONS.forEach((q, i) => console.log(q, qdSim[i].map((s, j) => `[${j + 1}]${s}`).join(' ')));
const show = (a, b) => console.log(SENTENCES[a][0], '↔', SENTENCES[b][0], sim[a][b]);
show(0, 1); show(0, 9); show(3, 0); show(3, 15); show(15, 16); show(7, 8); show(12, 14); show(12, 13);
