// Watches Gmail's message view for an opened email, classifies its body
// text on-device, and injects a small Spam / Not Spam badge above it.

const BADGE_ID = "spam-shield-badge";

function getOpenEmailBody() {
  // Gmail renders the open message body inside elements with role="listitem"
  // and the readable text sits in a div with class "a3s" (Gmail's stable
  // internal class name for the message body render).
  const bodyEl = document.querySelector(".a3s.aiL, .a3s");
  return bodyEl ? bodyEl.innerText.trim() : null;
}

function getSubjectContainer() {
  return document.querySelector("h2.hP"); // Gmail's subject line heading
}

function removeBadge() {
  const existing = document.getElementById(BADGE_ID);
  if (existing) existing.remove();
}

function renderBadge(result) {
  removeBadge();
  const subjectEl = getSubjectContainer();
  if (!subjectEl) return;

  const badge = document.createElement("div");
  badge.id = BADGE_ID;
  const isSpam = result.label === "SPAM";
  badge.style.cssText = `
    display: inline-flex;
    align-items: center;
    gap: 6px;
    margin: 8px 0;
    padding: 4px 10px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 600;
    font-family: Arial, sans-serif;
    background: ${isSpam ? "#fdecea" : "#e6f4ea"};
    color: ${isSpam ? "#c5221f" : "#188038"};
    border: 1px solid ${isSpam ? "#f6c1bd" : "#a8dab5"};
  `;
  badge.textContent = `${isSpam ? "⚠️" : "✅"} ${result.label} (${Math.round(
    result.confidence * 100
  )}% confidence)`;

  subjectEl.insertAdjacentElement("afterend", badge);
}

let lastClassifiedText = null;

async function checkCurrentEmail() {
  const text = getOpenEmailBody();
  if (!text || text === lastClassifiedText) return;
  lastClassifiedText = text;

  const model = await loadModel();
  const result = classify(text, model);
  renderBadge(result);
}

// Gmail is a single-page app -- content changes without a page reload,
// so we watch the DOM for changes instead of relying on load events.
const observer = new MutationObserver(() => {
  checkCurrentEmail();
});
observer.observe(document.body, { childList: true, subtree: true });

// Initial check in case an email is already open on load
checkCurrentEmail();
