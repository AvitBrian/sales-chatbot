document.addEventListener('DOMContentLoaded', () => {
    const log = document.getElementById('log');
    const form = document.getElementById('composer');
    const input = document.getElementById('message');
    const sendButton = document.getElementById('send');
    const count = document.getElementById('count');
    const reset = document.getElementById('reset');
    const status = document.getElementById('status');
    const greeting = document.getElementById('greeting').cloneNode(true);
    const apiUrl = form.dataset.api;
    const maxChars = Number(input.maxLength);

    // How the reply was chosen (see agreement_rule in salesbot/models.py)
    const METHODS = {
        agreement: 'Both methods agreed',
        classifier: 'Classifier, confirmed by search',
        semantic: 'Search overruled the classifier',
    };

    const el = (tag, className, text) => {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    };

    const checkModels = async () => {
        const text = status.querySelector('.status__text');
        try {
            const res = await fetch(status.dataset.health);
            const data = await res.json();
            status.classList.toggle('status--ok', res.ok);
            status.classList.toggle('status--down', !res.ok);
            text.textContent = res.ok ? `Models ready · ${data.responses} replies in the bank` : data.error;
        } catch {
            status.classList.add('status--down');
            text.textContent = 'Could not reach the server.';
        }
    };

    const autoGrow = () => {
        input.style.height = 'auto';
        input.style.height = Math.min(input.scrollHeight, 160) + 'px';
        const left = maxChars - input.value.length;
        count.textContent = left <= 50 ? `${left} left` : '';
    };

    const addMessage = (who, modifier) => {
        const item = el('li', `msg msg--${modifier}`);
        if (modifier === 'bot') item.appendChild(greeting.querySelector('.avatar').cloneNode(true));
        const body = el('div', 'msg__body');
        body.append(el('span', 'msg__who', who));
        item.appendChild(body);
        log.appendChild(item);
        reset.hidden = false;
        return body;
    };

    const candidates = (title, items, chosen, asPercent) => {
        const box = el('div');
        box.append(el('h4', '', title));
        const list = el('ol');
        items.forEach(({ response, score }) => {
            const li = el('li', response === chosen ? 'is-chosen' : '', response + ' ');
            li.append(el('span', 'score', asPercent ? `${Math.round(score * 100)}%` : score.toFixed(2)));
            list.appendChild(li);
        });
        box.appendChild(list);
        return box;
    };

    // A bar for the similarity of the returned reply, clamped to 0..1, with the value next to it
    const similarityMeter = (similarity) => {
        const meter = el('span', 'meter', 'match');
        const bar = el('span', 'meter__bar');
        const fill = el('span');
        const share = Math.max(0, Math.min(1, similarity));
        fill.style.width = `${share * 100}%`;
        bar.appendChild(fill);
        meter.append(bar, similarity.toFixed(2));
        return meter;
    };

    // The collapsible "Why this reply" box with both methods' top candidates
    const whyThisReply = (data) => {
        const why = el('details', 'why');
        why.append(el('summary', '', 'Why this reply'));
        const grid = el('div', 'why__grid');
        grid.append(
            candidates('Classifier (confidence)', data.alternatives.classifier, data.response, true),
            candidates('Semantic search (similarity)', data.alternatives.semantic, data.response, false),
        );
        why.appendChild(grid);
        return why;
    };

    const showReply = (body, data) => {
        body.append(el('p', 'msg__text', data.response));
        const meta = el('div', 'meta');
        meta.append(el('span', `method method--${data.method}`, METHODS[data.method] || data.method));
        meta.appendChild(similarityMeter(data.similarity));
        body.appendChild(meta);
        if (data.alternatives) body.appendChild(whyThisReply(data));
    };

    const sendMessage = async (message) => {
        addMessage('You', 'user').append(el('p', 'msg__text', message));
        const body = addMessage('Assistant', 'bot');
        const typing = el('div', 'msg__text typing');
        typing.setAttribute('aria-label', 'Finding a reply');
        typing.append(el('span'), el('span'), el('span'));
        body.appendChild(typing);
        body.scrollIntoView({ block: 'end', behavior: 'smooth' });
        sendButton.disabled = true;
        try {
            const res = await fetch(apiUrl, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message }),
            });
            const data = await res.json().catch(() => ({}));
            typing.remove();
            if (res.ok) {
                showReply(body, data);
            } else {
                body.parentElement.classList.add('msg--error');
                body.append(el('p', 'msg__text', data.error || `The server answered with status ${res.status}.`));
                if (res.status === 503) checkModels();
            }
        } catch {
            typing.remove();
            body.parentElement.classList.add('msg--error');
            body.append(el('p', 'msg__text', 'Could not reach the server. Check that it is running and try again.'));
        } finally {
            sendButton.disabled = false;
            body.scrollIntoView({ block: 'end', behavior: 'smooth' });
        }
    };

    form.addEventListener('submit', (event) => {
        event.preventDefault();
        const message = input.value.trim();
        if (!message) return;
        input.value = '';
        autoGrow();
        sendMessage(message);
    });

    input.addEventListener('input', autoGrow);
    input.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            form.requestSubmit();
        }
    });

    log.addEventListener('click', (event) => {
        const chip = event.target.closest('.chip');
        if (!chip) return;
        chip.parentElement.remove();
        sendMessage(chip.textContent.trim());
    });

    reset.addEventListener('click', () => {
        log.replaceChildren(greeting.cloneNode(true));
        reset.hidden = true;
        input.focus();
    });

    checkModels();
});
