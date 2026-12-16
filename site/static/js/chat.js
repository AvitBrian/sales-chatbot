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
    const matcher = window.salesbotMatcher;
    const maxChars = Number(input.maxLength);

    const el = (tag, className, text) => {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    };

    const checkModels = async () => {
        const text = status.querySelector('.status__text');
        if (matcher) {
            text.textContent = 'Loading the model';
            try {
                await matcher.ready;
                status.classList.add('status--ok');
                text.textContent = 'Ready';
            } catch {
                status.classList.add('status--down');
                text.textContent = 'Could not load the model. Reload the page to try again.';
            }
            return;
        }
        try {
            const res = await fetch(status.dataset.health);
            const data = await res.json();
            status.classList.toggle('status--ok', res.ok);
            status.classList.toggle('status--down', !res.ok);
            text.textContent = res.ok ? 'Ready' : data.error;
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

    const addMessage = (modifier) => {
        const item = el('li', `msg msg--${modifier}`);
        const body = el('div', 'msg__body');
        item.appendChild(body);
        log.appendChild(item);
        reset.hidden = false;
        return body;
    };

    const showReply = (body, data) => {
        body.append(el('p', 'msg__text', data.response));
    };

    const sendMessage = async (message) => {
        log.querySelector('.examples')?.remove();
        addMessage('user').append(el('p', 'msg__text', message));
        const body = addMessage('bot');
        const typing = el('div', 'msg__text typing');
        typing.setAttribute('aria-label', 'Finding a reply');
        typing.append(el('span'), el('span'), el('span'));
        body.appendChild(typing);
        body.scrollIntoView({ block: 'end', behavior: 'smooth' });
        sendButton.disabled = true;
        try {
            if (matcher) {
                const data = await matcher.predict(message);
                typing.remove();
                showReply(body, data);
                return;
            }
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
        sendMessage(chip.textContent.trim());
    });

    reset.addEventListener('click', () => {
        log.replaceChildren(greeting.cloneNode(true));
        reset.hidden = true;
        input.focus();
    });

    checkModels();
});
