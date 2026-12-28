let currentPredictions = [];

async function checkHealth() {
    try {
        const response = await fetch('/health');
        const data = await response.json();
        const badge = document.getElementById('api-status');
        if (data.status === 'healthy') {
            badge.innerHTML = '<span class="status-dot" style="color: #10b981">●</span> Sistema Online';
        } else {
            badge.innerHTML = '<span class="status-dot" style="color: #ef4444">●</span> Sistema Offline';
            badge.style.color = '#ef4444';
            badge.style.background = 'rgba(239, 68, 68, 0.1)';
        }
    } catch (e) {
        console.error('Health check failed', e);
    }
}

async function loadMetrics() {
    try {
        const response = await fetch('/api/v1/metrics');
        if (response.ok) {
            const data = await response.json();
            const { metrics, created_at, model_id } = data;
            document.getElementById('mae-value').textContent = metrics.mae.toFixed(2);
            document.getElementById('mape-value').textContent = metrics.mape.toFixed(1) + '%';
            document.getElementById('rmse-value').textContent = metrics.rmse.toFixed(2);
            document.getElementById('model-date').textContent =
                created_at ? new Date(created_at).toLocaleDateString() : model_id;
        }
    } catch (e) {
        console.error('Failed to load metrics', e);
    }
}

async function updateForecast() {
    const btn = document.getElementById('predict-btn');
    const horizonInput = document.getElementById('horizon-input');
    if (!horizonInput.reportValidity()) return;
    const result = document.getElementById('forecast-status');

    btn.disabled = true;
    btn.textContent = 'Calculando...';
    result.textContent = '';

    try {
        const response = await fetch(`/api/v1/forecast?horizon=${horizonInput.value}`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();

        currentPredictions = data.predictions;
        renderChart(currentPredictions);
        result.textContent = `Pronóstico de ${data.horizon} días · Día 1: ${currentPredictions[0].toFixed(2)} unidades`;
    } catch (e) {
        console.error('Forecast failed', e);
        result.textContent = 'No se pudo actualizar el pronóstico.';
    } finally {
        btn.disabled = false;
        btn.textContent = 'Actualizar Predicción';
    }
}

function renderChart(predictions) {
    const canvas = document.getElementById('forecastChart');
    const { width, height } = canvas.parentElement.getBoundingClientRect();
    const plotWidth = canvas.clientWidth || width;
    const plotHeight = canvas.clientHeight || height;
    const pixelRatio = window.devicePixelRatio || 1;
    canvas.width = Math.round(plotWidth * pixelRatio);
    canvas.height = Math.round(plotHeight * pixelRatio);

    const ctx = canvas.getContext('2d');
    ctx.scale(pixelRatio, pixelRatio);
    const left = 48;
    const right = plotWidth - 16;
    const top = 18;
    const bottom = plotHeight - 42;
    const min = Math.floor(Math.min(...predictions) / 10) * 10;
    const max = Math.max(min + 10, Math.ceil(Math.max(...predictions) / 10) * 10);
    const x = (index) => predictions.length === 1
        ? (left + right) / 2
        : left + index / (predictions.length - 1) * (right - left);
    const y = (value) => bottom - (value - min) / (max - min) * (bottom - top);

    ctx.font = '12px system-ui';
    ctx.fillStyle = '#cbd5e1';
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let tick = 0; tick <= 4; tick++) {
        const value = min + tick * (max - min) / 4;
        ctx.fillText(value.toLocaleString('es'), left - 8, y(value));
        ctx.beginPath();
        ctx.moveTo(left, y(value));
        ctx.lineTo(right, y(value));
        ctx.stroke();
    }

    ctx.strokeStyle = '#a5b4fc';
    ctx.fillStyle = '#a5b4fc';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    predictions.forEach((value, index) => {
        if (index === 0) ctx.moveTo(x(index), y(value));
        else ctx.lineTo(x(index), y(value));
    });
    ctx.stroke();
    predictions.forEach((value, index) => {
        ctx.beginPath();
        ctx.arc(x(index), y(value), 2.5, 0, Math.PI * 2);
        ctx.fill();
    });

    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'center';
    ctx.fillText('Día 1', left, bottom + 21);
    if (predictions.length > 1) {
        ctx.textAlign = 'right';
        ctx.fillText(`Día ${predictions.length}`, right, bottom + 21);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    checkHealth();
    loadMetrics();
    updateForecast();
    window.addEventListener('resize', () => {
        if (currentPredictions.length) renderChart(currentPredictions);
    });
});
