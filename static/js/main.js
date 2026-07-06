async function sendMessage() {
  const input = document.getElementById('chat-input');
  const box = document.getElementById('chat-messages');
  const msg = input.value.trim();
  if (!msg) return;

  box.innerHTML += `<div class="chat-msg user"><span class="bubble">${msg}</span></div>`;
  input.value = '';
  box.scrollTop = box.scrollHeight;

  const res = await fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message: msg })
  });
  const data = await res.json();
  box.innerHTML += `<div class="chat-msg bot"><span class="bubble">${data.reply}</span></div>`;
  box.scrollTop = box.scrollHeight;
}

document.getElementById('chat-input')?.addEventListener('keypress', e => {
  if (e.key === 'Enter') sendMessage();
});
