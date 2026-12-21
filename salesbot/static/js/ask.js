// The static site answers with the matcher running in the browser (matcher.js); the app asks the server.
const askBot = async (url, message) => {
    if (window.salesbotMatcher) {
        return window.salesbotMatcher.predict(message).catch(() => {
            throw new Error('Could not load the model. Reload the page to try again.');
        });
    }
    const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message }),
    }).catch(() => {
        throw new Error('Could not reach the server. Check that it is running and try again.');
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    return data;
};
