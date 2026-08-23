(function () {
  const body = document.getElementById('body');
  const counter = document.getElementById('char-count');
  const subject = document.getElementById('subject');
  const sender = document.getElementById('sender');

  function updateCounter() {
    const total = (subject?.value.length || 0) + (sender?.value.length || 0) + (body?.value.length || 0);
    if (counter) counter.textContent = `${total} characters`;
  }
  [body, subject, sender].forEach(el => el?.addEventListener('input', updateCounter));
  updateCounter();

  const spam = document.getElementById('sample-spam');
  const ham = document.getElementById('sample-ham');

  if (spam) {
    spam.addEventListener('click', () => {
      subject.value = 'WINNER!! You have been selected for a $1000 prize';
      sender.value = 'promos@offers.example';
      body.value = 'CONGRATULATIONS! As a valued network customer you have been selected to receive a $1000 prize. Call 09061701461 to claim your reward now. This is a limited time offer, act immediately!';
      updateCounter();
    });
  }
  if (ham) {
    ham.addEventListener('click', () => {
      subject.value = 'Lunch tomorrow?';
      sender.value = 'alex@friends.example';
      body.value = 'Hey, are we still on for lunch tomorrow at 1pm? I will be at the usual place near the office. Let me know if that still works for you.';
      updateCounter();
    });
  }
})();