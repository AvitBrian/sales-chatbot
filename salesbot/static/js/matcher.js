// The static site has no server: the fine-tuned matcher runs here, with transformers.js.
const LIBRARY = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js';
const SPEAKER = /^\s*(customer|salesman|salesperson)\s*:\s*/i;
const site = new URL('../../', import.meta.url);

const load = async () => {
    const { pipeline, env } = await import(LIBRARY);
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    env.localModelPath = new URL('model/', site).href;
    const [embed, replies, vectors] = await Promise.all([
        pipeline('feature-extraction', 'matcher', { dtype: 'q8' }),
        fetch(new URL('data/replies.json', site)).then((res) => res.json()),
        fetch(new URL('data/embeddings.bin', site)).then((res) => res.arrayBuffer()),
    ]);
    return { embed, replies, vectors: new Float32Array(vectors) };
};

const ready = load();

const closest = async (message, count) => {
    const { embed, replies, vectors } = await ready;
    const query = (await embed(message.replace(SPEAKER, '').trim(), { pooling: 'mean', normalize: true })).data;
    const size = query.length;
    return replies
        .map((response, i) => {
            let score = 0;
            for (let j = 0; j < size; j++) score += query[j] * vectors[i * size + j];
            return { response, score };
        })
        .sort((a, b) => b.score - a.score)
        .slice(0, count);
};

window.salesbotMatcher = {
    ready,
    async predict(message) {
        const semantic = await closest(message, 3);
        return { response: semantic[0].response, method: 'semantic', similarity: semantic[0].score, alternatives: { semantic } };
    },
};
