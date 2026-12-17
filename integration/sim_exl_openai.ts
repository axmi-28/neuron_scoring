// Draft: example-level logprob simulation for the Neuronpedia webapp, using any OpenAI-compatible chat API
// that returns top_logprobs for generated tokens (OpenAI, many OpenRouter providers, vLLM, Together, ...).
// Python reference: nscore/scorers/simulation.py::simulate_examples (+ example_metrics).
//
// Why this variant: the token-level simulator needs *prompt* logprobs, which hosted chat APIs don't return.
// Here each example costs one request that generates ONE token (the rating digit); the shared instruction
// prefix is identical across requests, so provider prompt caching makes the marginal cost ~one crop
// (~40 tokens) per example. 53 examples ≈ 2.3k uncached tokens per explanation.
//
// Inputs are the pole-oriented, held-out, stratified examples (see nscore/examples.py): top ranks 13-24,
// all quantile bands, 6 opposite-pole examples, each cropped to 24 tokens before / 8 after the peak, with
// RAW (not per-example rescaled) activations.

type ScoringExample = { tokens: string[]; acts: number[]; source: 'top' | 'band' | 'anti' };

// Same text as nscore/scorers/simulation.py::SYSTEM (the Python results were produced with it).
const SYSTEM =
  'You are an expert at predicting the behavior of individual neurons inside a language model. ' +
  'Given a short explanation of what a neuron responds to, you predict how strongly it fires on each token of a text.';

const instructions = (explanation: string) =>
  `We are studying one neuron. Its explanation:\n"${explanation.trim()}"\n\n` +
  'For each text, rate how strongly the neuron fires ANYWHERE in the text, from 0 (not at all) to 9 (as strongly as ' +
  'it ever fires). The neuron is silent (0) on most texts; it fires only where the explanation applies.';

async function expectedLevel(
  client: { chat: { completions: { create: (a: any) => Promise<any> } } },
  model: string,
  explanation: string,
  text: string,
): Promise<number> {
  const res = await client.chat.completions.create({
    model,
    messages: [
      { role: 'system', content: SYSTEM },
      // Keep the explanation-dependent part first and identical across examples so prefix caching applies.
      // (The MLX reference puts "Text: ...\nRating (0-9): " at the start of the assistant turn instead, so the
      // instruction prefix is cached once; with a chat API the text must go in the user turn.)
      { role: 'user', content: `${instructions(explanation)}\n\nText: ${text.replace(/\n/g, ' ')}\nRating (0-9):` },
    ],
    max_tokens: 1,
    temperature: 0,
    logprobs: true,
    top_logprobs: 20,
  });
  const top: { token: string; logprob: number }[] = res.choices[0].logprobs?.content?.[0]?.top_logprobs ?? [];
  const p = new Array(10).fill(0);
  for (const t of top) {
    const d = t.token.trim();
    if (/^[0-9]$/.test(d)) p[Number(d)] += Math.exp(t.logprob);
  }
  const z = p.reduce((a, b) => a + b, 0);
  return z > 0 ? p.reduce((acc, pi, i) => acc + i * pi, 0) / z : 0;
}

function pearson(x: number[], y: number[]): number {
  const n = x.length;
  const mx = x.reduce((a, b) => a + b, 0) / n;
  const my = y.reduce((a, b) => a + b, 0) / n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
    syy += (y[i] - my) ** 2;
  }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : 0;
}

/** Score = Pearson(E[rating], true peak activation) over the stratified held-out examples ("exl_corr"). */
export async function scoreExampleLevel(
  client: any,
  model: string,
  explanation: string,
  examples: ScoringExample[],
  concurrency = 8,
): Promise<{ score: number; predicted: number[]; peaks: number[] }> {
  const predicted: number[] = new Array(examples.length);
  for (let i = 0; i < examples.length; i += concurrency) {
    const batch = examples.slice(i, i + concurrency);
    const out = await Promise.all(batch.map((e) => expectedLevel(client, model, explanation, e.tokens.join(''))));
    out.forEach((v, j) => {
      predicted[i + j] = v;
    });
  }
  const peaks = examples.map((e) => Math.max(0, ...e.acts));
  return { score: pearson(predicted, peaks), predicted, peaks };
}
