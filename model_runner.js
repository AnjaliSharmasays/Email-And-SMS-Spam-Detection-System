// Reimplements the same preprocessing -> TF-IDF -> Multinomial Naive Bayes
// pipeline as the Python app, using the weights exported by export_model.py.

let MODEL = null;

async function loadModel() {
  if (MODEL) return MODEL;
  const url = chrome.runtime.getURL("model.json");
  const res = await fetch(url);
  MODEL = await res.json();
  return MODEL;
}

function preprocess(text) {
  const tokens = text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter(Boolean);

  return tokens
    .filter((t) => !STOPWORDS.has(t) && t.length > 1)
    .map(porterStem);
}

function vectorize(tokens, model) {
  // raw term counts restricted to vocabulary
  const counts = {};
  for (const tok of tokens) {
    if (tok in model.vocabulary) {
      counts[tok] = (counts[tok] || 0) + 1;
    }
  }

  // sklearn's default TfidfVectorizer applies L2-normalized
  // (count * idf) vectors. We only need the nonzero entries.
  const entries = [];
  let sumSquares = 0;
  for (const tok in counts) {
    const idx = model.vocabulary[tok];
    const tf = counts[tok];
    const idf = model.idf[idx];
    const val = tf * idf;
    entries.push([idx, val]);
    sumSquares += val * val;
  }
  const norm = Math.sqrt(sumSquares) || 1;
  return entries.map(([idx, val]) => [idx, val / norm]);
}

function classify(text, model) {
  const tokens = preprocess(text);
  const vec = vectorize(tokens, model);

  const scores = model.classes.map((_, ci) => {
    let logProb = model.class_log_prior[ci];
    for (const [idx, val] of vec) {
      logProb += val * model.feature_log_prob[ci][idx];
    }
    return logProb;
  });

  // softmax over the two class log-scores for a confidence %
  const maxScore = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - maxScore));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((e) => e / sumExp);

  let bestIdx = 0;
  for (let i = 1; i < scores.length; i++) {
    if (scores[i] > scores[bestIdx]) bestIdx = i;
  }

  return {
    label: model.classes[bestIdx] === 1 ? "SPAM" : "NOT SPAM",
    confidence: probs[bestIdx],
    tokensUsed: tokens,
  };
}
