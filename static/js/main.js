/**
 * ============================================
 * ChurnGuard — Human-Friendly Interactions
 * ============================================
 * Makes the app feel alive and responsive.
 */

document.addEventListener("DOMContentLoaded", function () {

    // ---- Greeting based on time of day ----
    const greetingEl = document.querySelector(".hero-greeting");
    if (greetingEl && greetingEl.textContent.includes("Hey there")) {
        const hour = new Date().getHours();
        let greeting = "👋 Hey there!";
        if (hour < 12) greeting = "🌅 Good morning!";
        else if (hour < 17) greeting = "☀️ Good afternoon!";
        else if (hour < 21) greeting = "🌇 Good evening!";
        else greeting = "🌙 Working late?";
        greetingEl.textContent = greeting;
    }

    // ---- Auto-calculate TotalCharges ----
    const tenureInput = document.getElementById("tenure");
    const monthlyInput = document.getElementById("MonthlyCharges");
    const totalInput = document.getElementById("TotalCharges");

    function autoCalcTotal() {
        if (tenureInput && monthlyInput && totalInput) {
            const tenure = parseFloat(tenureInput.value) || 0;
            const monthly = parseFloat(monthlyInput.value) || 0;
            if (!totalInput.value || totalInput.dataset.autoCalc === "true") {
                totalInput.value = (tenure * monthly).toFixed(2);
                totalInput.dataset.autoCalc = "true";
            }
        }
    }

    if (tenureInput) tenureInput.addEventListener("input", autoCalcTotal);
    if (monthlyInput) monthlyInput.addEventListener("input", autoCalcTotal);
    if (totalInput) {
        totalInput.addEventListener("input", function () {
            totalInput.dataset.autoCalc = "false";
        });
    }
    autoCalcTotal();

    // ---- Friendly loading state on submit ----
    const form = document.getElementById("prediction-form");
    if (form) {
        form.addEventListener("submit", function () {
            const btn = document.getElementById("predict-button");
            if (btn) {
                const messages = [
                    "Thinking...",
                    "Crunching numbers...",
                    "Asking the model...",
                    "Almost there...",
                ];
                const msg = messages[Math.floor(Math.random() * messages.length)];
                btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>' + msg;
                btn.disabled = true;
                btn.style.opacity = "0.85";
            }
        });
    }

    // ---- Animate gauge on result page ----
    const gaugeFill = document.getElementById("gauge-fill");
    if (gaugeFill) {
        gaugeFill.style.width = "0%";
        requestAnimationFrame(function () {
            requestAnimationFrame(function () {
                gaugeFill.style.width = gaugeFill.style.getPropertyValue("--gauge-width");
            });
        });
    }

    // ---- Counter animation for gauge value ----
    const gaugeValue = document.getElementById("gauge-value");
    if (gaugeValue) {
        const target = parseFloat(gaugeValue.textContent);
        if (!isNaN(target)) {
            let current = 0;
            const duration = 1200;
            const startTime = performance.now();

            function animateCounter(now) {
                const elapsed = now - startTime;
                const progress = Math.min(elapsed / duration, 1);
                // Ease out cubic
                const eased = 1 - Math.pow(1 - progress, 3);
                current = target * eased;
                gaugeValue.textContent = current.toFixed(1) + "%";
                if (progress < 1) requestAnimationFrame(animateCounter);
            }
            requestAnimationFrame(animateCounter);
        }
    }

    // ---- Smooth scroll ----
    document.querySelectorAll('a[href^="#"]').forEach(function (anchor) {
        anchor.addEventListener("click", function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute("href"));
            if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
        });
    });

    // ---- Gentle hover sound-like feedback on cards ----
    document.querySelectorAll(".glass-card").forEach(function (card) {
        card.addEventListener("mouseenter", function () {
            this.style.transition = "transform 0.5s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.3s ease, border-color 0.3s ease";
        });
    });
});
