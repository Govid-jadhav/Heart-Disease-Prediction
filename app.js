
/********************\n     * Tiny sample data *\n     ********************/
// Columns order: [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
// target: 1 = heart disease, 0 = no disease
const sampleData = [
    { x: [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1], y: 1 },
    { x: [37, 1, 2, 130, 250, 0, 1, 187, 0, 3.5, 0, 0, 2], y: 1 },
    { x: [41, 0, 1, 130, 204, 0, 0, 172, 0, 1.4, 2, 0, 2], y: 1 },
    { x: [56, 1, 1, 120, 236, 0, 1, 178, 0, 0.8, 2, 0, 2], y: 1 },
    { x: [57, 0, 0, 120, 354, 0, 1, 163, 1, 0.6, 2, 0, 2], y: 1 },
    { x: [57, 1, 0, 140, 192, 0, 1, 148, 0, 0.4, 1, 0, 1], y: 0 },
    { x: [56, 0, 1, 140, 294, 0, 0, 153, 0, 1.3, 1, 0, 2], y: 0 },
    { x: [44, 1, 1, 120, 263, 0, 1, 173, 0, 0.0, 2, 0, 3], y: 0 },
    { x: [52, 1, 2, 172, 199, 1, 1, 162, 0, 0.5, 2, 0, 3], y: 0 },
    { x: [57, 1, 2, 150, 168, 0, 1, 174, 0, 1.6, 1, 0, 2], y: 0 },
    { x: [54, 1, 0, 140, 239, 0, 1, 160, 0, 1.2, 2, 0, 2], y: 0 },
    { x: [48, 1, 2, 130, 245, 0, 2, 180, 0, 0.2, 1, 0, 3], y: 1 },
    { x: [49, 1, 1, 130, 266, 0, 1, 171, 0, 0.6, 2, 0, 2], y: 1 },
    { x: [64, 1, 3, 110, 211, 0, 0, 144, 1, 1.8, 1, 0, 2], y: 1 },
    { x: [58, 0, 3, 150, 283, 1, 0, 162, 0, 1.0, 2, 0, 2], y: 1 }
];

const K = 5; // neighbors for KNN

function getInputs() {
    const ids = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"];
    return ids.map(id => parseFloat(document.getElementById(id).value));
}

/****************
 * Standardize *
 ****************/
function mean(arr) { return arr.reduce((a, b) => a + b, 0) / arr.length }
function std(arr) { const m = mean(arr); return Math.sqrt(arr.reduce((s, v) => s + (v - m) * (v - m), 0) / arr.length + 1e-9) }

function getFeatureStats(data) {
    const cols = 13;
    const M = Array(cols).fill(0);
    const S = Array(cols).fill(0);
    for (let j = 0; j < cols; j++) {
        const col = data.map(d => d.x[j]);
        M[j] = mean(col); S[j] = std(col);
    }
    return { M, S };
}

const stats = getFeatureStats(sampleData);

function zTransform(x) {
    return x.map((v, i) => (v - stats.M[i]) / (stats.S[i] || 1));
}

/********
 * KNN *
 ********/
function knnPredict(x) {
    const zx = zTransform(x);
    const dists = sampleData.map(d => {
        const zx_d = zTransform(d.x);
        let s = 0; for (let i = 0; i < zx.length; i++) { const diff = zx[i] - zx_d[i]; s += diff * diff; }
        return { dist: Math.sqrt(s), y: d.y };
    });
    dists.sort((a, b) => a.dist - b.dist);
    const k = Math.min(K, dists.length);
    let votes = 0; for (let i = 0; i < k; i++) { votes += dists[i].y; }
    const prob = votes / k; // simple proportion as probability proxy
    const pred = prob >= 0.5 ? 1 : 0;
    return { pred, prob };
}

/**********************
 * Gaussian Naive Bayes
 **********************/
function classStats(data) {
    const cols = 13; const byClass = { 0: [], 1: [] };
    data.forEach(d => byClass[d.y].push(d.x));
    const params = {};
    for (const c of [0, 1]) {
        const Xc = byClass[c];
        const mu = Array(cols).fill(0).map((_, j) => mean(Xc.map(r => r[j])));
        const varr = Array(cols).fill(0).map((_, j) => {
            const m = mu[j];
            return mean(Xc.map(r => (r[j] - m) * (r[j] - m))) + 1e-6; // smoothing
        });
        params[c] = { mu, varr, prior: Xc.length / data.length };
    }
    return params;
}

const nbParams = classStats(sampleData);

function gaussianPDF(x, mu, varr) {
    const coeff = 1 / Math.sqrt(2 * Math.PI * varr);
    const expo = -((x - mu) * (x - mu)) / (2 * varr);
    return coeff * Math.exp(expo);
}

function nbPredict(x) {
    const classes = [0, 1];
    const logPost = {};
    for (const c of classes) {
        const { mu, varr, prior } = nbParams[c];
        let logp = Math.log(prior + 1e-9);
        for (let j = 0; j < x.length; j++) {
            const p = gaussianPDF(x[j], mu[j], varr[j]);
            logp += Math.log(p + 1e-12);
        }
        logPost[c] = logp;
    }
    const maxC = logPost[1] > logPost[0] ? 1 : 0;
    // softmax to get probability estimate
    const a = Math.max(logPost[0], logPost[1]);
    const e0 = Math.exp(logPost[0] - a), e1 = Math.exp(logPost[1] - a);
    const prob1 = e1 / (e0 + e1);
    return { pred: maxC, prob: prob1 };
}

/****************
 * UI Handlers  *
 ****************/
let active = 'knn';
const btnK = document.getElementById('btn-knn');
const btnN = document.getElementById('btn-nb');
const predictBtn = document.getElementById('predictBtn');
const resetBtn = document.getElementById('resetBtn');
const modelLabel = document.getElementById('activeModel');
const badge = document.getElementById('predictionBadge');
const probLine = document.getElementById('probLine');
const explain = document.getElementById('explain');

function setActive(model) {
    active = model;
    btnK.classList.toggle('active', model === 'knn');
    btnN.classList.toggle('active', model === 'nb');
    modelLabel.textContent = model === 'knn' ? 'KNN (k=5)' : 'Gaussian Naive Bayes';
    probLine.textContent = 'Probability: –';
    badge.textContent = 'No Prediction Yet';
    badge.className = 'badge ok';
    explain.textContent = 'Adjust inputs and click Predict.';
}

btnK.addEventListener('click', () => setActive('knn'));
btnN.addEventListener('click', () => setActive('nb'));
setActive('knn');

predictBtn.addEventListener('click', () => {
    const x = getInputs();
    const { pred, prob } = active === 'knn' ? knnPredict(x) : nbPredict(x);
    const label = pred === 1 ? 'Heart Disease (1)' : 'No Disease (0)';
    badge.textContent = label;
    badge.className = 'badge ' + (pred === 1 ? 'bad' : 'ok');
    probLine.textContent = 'Probability (class 1): ' + (prob * 100).toFixed(1) + '%';
    explain.textContent = active === 'knn' ?
        'KNN looks at the 5 closest patients in the sample and votes.' :
        'Naive Bayes multiplies per-feature Gaussian likelihoods with class priors.';
});

resetBtn.addEventListener('click', () => {
    document.querySelectorAll('#formGrid input, #formGrid select').forEach(el => {
        if (el.tagName === 'SELECT') { el.selectedIndex = 0; }
        if (el.type === 'number') { el.value = el.defaultValue; }
    });
    setActive('knn');
});
