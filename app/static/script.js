let chartInstance = null;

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
            document.getElementById('mae-value').textContent = data.mae.toFixed(2);
            document.getElementById('mape-value').textContent = data.mape.toFixed(1) + '%';
            document.getElementById('rmse-value').textContent = data.rmse.toFixed(2);

            // Simular fecha del modelo si no viene
            document.getElementById('model-date').textContent = new Date().toLocaleDateString();
        }
    } catch (e) {
        console.error('Failed to load metrics', e);
    }
}

async function updateForecast() {
    const btn = document.getElementById('predict-btn');
    const horizonInput = document.getElementById('horizon-input');
    const horizon = horizonInput.value;

    btn.disabled = true;
    btn.textContent = 'Calculando...';

    try {
        const response = await fetch(`/api/v1/forecast?horizon=${horizon}`);
        const data = await response.json();

        renderChart(data.predictions);
    } catch (e) {
        console.error('Forecast failed', e);
        alert('Error al obtener predicciones');
    } finally {
        btn.disabled = false;
        btn.textContent = 'Actualizar Predicción';
    }
}

function renderChart(predictions) {
    const ctx = document.getElementById('forecastChart');

    // Generar etiquetas de fecha
    const labels = Array.from({ length: predictions.length }, (_, i) => {
        const d = new Date();
        d.setDate(d.getDate() + i + 1);
        return d.toLocaleDateString();
    });

    if (chartInstance) {
        chartInstance.destroy();
    }

    chartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Demanda Predicha',
                data: predictions,
                borderColor: '#818cf8',
                backgroundColor: 'rgba(129, 140, 248, 0.1)',
                borderWidth: 3,
                tension: 0.4,
                fill: true,
                pointBackgroundColor: '#c084fc',
                pointBorderColor: '#fff',
                pointHoverBackgroundColor: '#fff',
                pointHoverBorderColor: '#c084fc'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: '#94a3b8' }
                },
                tooltip: {
                    mode: 'index',
                    intersect: false,
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    titleColor: '#f8fafc',
                    bodyColor: '#cbd5e1',
                    borderColor: 'rgba(255,255,255,0.1)',
                    borderWidth: 1
                }
            },
            scales: {
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#94a3b8' }
                },
                x: {
                    grid: { display: false },
                    ticks: { color: '#94a3b8' }
                }
            }
        }
    });
}

// Inicialización
document.addEventListener('DOMContentLoaded', () => {
    checkHealth();
    loadMetrics(); // Intentar cargar métricas
    updateForecast(); // Cargar forecast inicial
});
