document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('inspect');
    const input = document.getElementById('inspect-message');
    const result = document.getElementById('inspect-result');
    const reply = document.getElementById('inspect-reply');
    const method = document.getElementById('inspect-method');
    const similarity = document.getElementById('inspect-similarity');

    // The three methods in salesbot/models.py
    const OUTCOMES = {
        agreement: 'BERT kept the closest reply',
        reranked: 'BERT chose another reply from the shortlist',
        semantic: 'The matcher alone chose this reply',
    };

    const fillReplies = (id, items, chosen, asPercent) => {
        const list = document.getElementById(id);
        list.replaceChildren(...items.map(({ response, score }) => {
            const item = document.createElement('li');
            if (response === chosen) item.className = 'is-chosen';
            const scoreLabel = document.createElement('span');
            scoreLabel.className = 'score';
            scoreLabel.textContent = asPercent ? `${Math.round(score * 100)}%` : score.toFixed(2);
            item.append(response, ' ', scoreLabel);
            return item;
        }));
    };

    form.addEventListener('submit', async (event) => {
        event.preventDefault();
        const message = input.value.trim();
        if (!message) return;
        result.hidden = false;
        reply.textContent = 'Finding a reply…';
        method.textContent = '';
        similarity.textContent = '';
        try {
            const res = await fetch(form.dataset.api, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message }),
            });
            const data = await res.json();
            if (!res.ok) {
                reply.textContent = data.error || `The server answered with status ${res.status}.`;
                return;
            }
            reply.textContent = data.response;
            method.textContent = OUTCOMES[data.method] || data.method;
            method.className = `method method--${data.method}`;
            similarity.textContent = `similarity ${data.similarity.toFixed(2)}`;
            fillReplies('inspect-semantic', data.alternatives.semantic, data.response, false);
            fillReplies('inspect-reranked', data.alternatives.reranked, data.response, true);
        } catch {
            reply.textContent = 'Could not reach the server. Check that it is running and try again.';
        }
    });
});
