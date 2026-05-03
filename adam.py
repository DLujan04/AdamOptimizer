import os
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

np.random.seed(42)
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'figure.dpi': 120,
})

class AdamOptimizer:
    """
    Adaptive Moment Estimation (Adam).

    Parámetros
    ----------
    learning_rate : float  — tasa de aprendizaje (α). Default: 0.001
    beta1         : float  — decaimiento 1er momento.  Default: 0.9
    beta2         : float  — decaimiento 2do momento.  Default: 0.999
    epsilon       : float  — estabilidad numérica.     Default: 1e-8
    """

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr, self.beta1, self.beta2, self.epsilon = learning_rate, beta1, beta2, epsilon
        self.t, self.m, self.v = 0, None, None

    def update(self, params, grads):
        """Actualiza parámetros con Adam. Inicializa momentos en la primera llamada."""
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1 - self.beta2) * grads ** 2
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)

    def reset(self):
        self.t, self.m, self.v = 0, None, None

def quadratic(p):        return np.sum(p ** 2)
def quadratic_grad(p):   return 2 * p

def rosenbrock(p):
    x, y = p[0], p[1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def rosenbrock_grad(p):
    x, y = p[0], p[1]
    return np.array([-2*(1-x) - 400*x*(y-x**2), 200*(y-x**2)])

def beale(p):
    x, y = p[0], p[1]
    return (1.5-x+x*y)**2 + (2.25-x+x*y**2)**2 + (2.625-x+x*y**3)**2

def beale_grad(p, h=1e-5):
    """Gradiente numérico (diferencias finitas)."""
    g = np.zeros_like(p)
    for i in range(len(p)):
        pp, pm = p.copy(), p.copy()
        pp[i] += h; pm[i] -= h
        g[i] = (beale(pp) - beale(pm)) / (2 * h)
    return g

def mse_loss(w, X, y):      return np.mean((X @ w - y) ** 2)
def mse_grad(w, X, y):      return (2 / len(y)) * X.T @ (X @ w - y)

def _sigmoid(z):            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def binary_cross_entropy(w, X, y):
    s = np.clip(_sigmoid(X @ w), 1e-15, 1 - 1e-15)
    return -np.mean(y * np.log(s) + (1 - y) * np.log(1 - s))

def bce_grad(w, X, y):      return (1 / len(y)) * X.T @ (_sigmoid(X @ w) - y)

def _run(fn, fn_grad, p0, iters, lr, **kw):
    """Bucle genérico: devuelve (losses, param_history)."""
    adam = AdamOptimizer(learning_rate=lr, **kw)
    p, losses, ph = p0.copy(), [], [p0.copy()]
    for _ in range(iters):
        losses.append(fn(p))
        p = adam.update(p, fn_grad(p))
        ph.append(p.copy())
    return losses, ph

def test_quadratic():
    print("\n" + "="*55)
    print("PRUEBA 1: Cuadrática  f(x,y) = x² + y²")
    print("="*55)
    losses, ph = _run(quadratic, quadratic_grad, np.array([-3.0, 4.0]), 500, lr=0.1)
    print(f"  Inicio: {ph[0]}  →  Final: {ph[-1]}")
    print(f"  Pérdida final: {losses[-1]:.2e}")
    print(f"  Convergió en: {next((i for i,l in enumerate(losses) if l < 1e-4), 500)} iter. (umbral 1e-4)")
    return losses, ph

def test_rosenbrock():
    print("\n" + "="*55)
    print("PRUEBA 2: Rosenbrock  f(x,y) = (1-x)² + 100(y-x²)²")
    print("="*55)
    losses, ph = _run(rosenbrock, rosenbrock_grad, np.array([-1.5, 2.5]), 10000, lr=0.001)
    print(f"  Inicio: {ph[0]}  →  Final: {np.round(ph[-1], 4)}")
    print(f"  Pérdida final: {losses[-1]:.2e}")
    print(f"  Convergió en: {next((i for i,l in enumerate(losses) if l < 0.01), 10000)} iter. (umbral 0.01)")
    return losses, ph

def test_beale():
    print("\n" + "="*55)
    print("PRUEBA 3: Beale  (mínimo en (3, 0.5))")
    print("="*55)
    losses, ph = _run(beale, beale_grad, np.array([0.5, 0.5]), 5000, lr=0.005)
    print(f"  Inicio: {ph[0]}  →  Final: {np.round(ph[-1], 4)}")
    print(f"  Pérdida final: {losses[-1]:.4f}")
    return losses, ph

def test_linear_regression():
    print("\n" + "="*55)
    print("PRUEBA 4: Regresión Lineal (Mini-batch MSE)")
    print("="*55)
    n, nf = 200, 2
    X = np.hstack([np.random.randn(n, nf), np.ones((n, 1))])
    true_w = np.array([2.0, -3.0, 1.0])
    y = X @ true_w + 0.1 * np.random.randn(n)

    adam = AdamOptimizer(learning_rate=0.01)
    w, losses, bs = np.zeros(3), [], 32
    for _ in range(200):
        idx = np.random.permutation(n)
        epoch_loss = 0
        for s in range(0, n, bs):
            b = idx[s:s+bs]
            w = adam.update(w, mse_grad(w, X[b], y[b]))
            epoch_loss += mse_loss(w, X[b], y[b])
        losses.append(epoch_loss / (n // bs))

    print(f"  Pesos reales   : {true_w}")
    print(f"  Pesos aprendidos: {np.round(w, 4)}")
    print(f"  Error máx. coef.: {np.max(np.abs(w - true_w)):.4f}")
    return losses, w, true_w

def test_logistic_regression():
    print("\n" + "="*55)
    print("PRUEBA 5: Clasificación Logística (BCE)")
    print("="*55)
    n = 300
    X = np.vstack([np.random.randn(n//2, 2) + [2, 2],
                   np.random.randn(n//2, 2) + [-2, -2]])
    X = np.hstack([X, np.ones((n, 1))])
    y = np.hstack([np.ones(n//2), np.zeros(n//2)])

    adam = AdamOptimizer(learning_rate=0.05)
    w, losses = np.zeros(3), []
    for _ in range(300):
        losses.append(binary_cross_entropy(w, X, y))
        w = adam.update(w, bce_grad(w, X, y))

    acc = np.mean((_sigmoid(X @ w) >= 0.5) == y)
    print(f"  Accuracy final: {acc*100:.2f}%  |  Pérdida final: {losses[-1]:.4f}")
    return losses, X, y, w

def test_hyperparameters():
    print("\n" + "="*55)
    print("PRUEBA 6: Comparación de Learning Rates (Rosenbrock)")
    print("="*55)
    lrs = [0.01, 0.001, 0.0001, 0.1]
    results = {}
    for lr in lrs:
        losses, _ = _run(rosenbrock, rosenbrock_grad, np.array([-1.5, 2.5]), 3000, lr=lr)
        results[lr] = losses
        print(f"  lr={lr:6.4f}  →  pérdida final: {losses[-1]:.4f}")
    return results

def plot_all(losses_quad, ph_quad,
             losses_rosen, ph_rosen,
             losses_beale,
             losses_linreg,
             losses_log, X_log, y_log, w_log,
             lr_results):

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adam_results.png")

    fig = plt.figure(figsize=(18, 22))
    fig.suptitle("Optimizador Adam — Resultados de Pruebas", fontsize=16, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.5, wspace=0.38)

    # Cuadrática — convergencia
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.semilogy(losses_quad, color='#2196F3', lw=2)
    ax1.set_title("Prueba 1: Cuadrática\nConvergencia (log)")
    ax1.set_xlabel("Iteración"); ax1.set_ylabel("Pérdida (log)")
    ax1.grid(True, alpha=0.3)

    # Cuadrática — trayectoria
    ax2 = fig.add_subplot(gs[0, 1])
    xr, yr = np.linspace(-3.5, 0.5, 200), np.linspace(-0.5, 4.5, 200)
    Xg, Yg = np.meshgrid(xr, yr)
    ax2.contourf(Xg, Yg, Xg**2 + Yg**2, levels=25, cmap='Blues', alpha=0.6)
    t = np.array(ph_quad[:100])
    ax2.plot(t[:,0], t[:,1], 'r-o', ms=3, lw=1.5, label='Trayectoria')
    ax2.plot(t[0,0], t[0,1], 'gs', ms=9, label='Inicio')
    ax2.plot(0, 0, 'r*', ms=12, label='Mínimo')
    ax2.set_title("Prueba 1: Trayectoria\n(primeras 100 iter.)"); ax2.set_xlabel("x"); ax2.set_ylabel("y")
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    # Rosenbrock — convergencia
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.semilogy(losses_rosen, color='#E91E63', lw=2)
    ax3.set_title("Prueba 2: Rosenbrock\nConvergencia (log)")
    ax3.set_xlabel("Iteración"); ax3.set_ylabel("Pérdida (log)")
    ax3.grid(True, alpha=0.3)

    # Rosenbrock — trayectoria
    ax4 = fig.add_subplot(gs[1, 0])
    xr2, yr2 = np.linspace(-2.0, 1.5, 300), np.linspace(-0.5, 3.0, 300)
    Xr, Yr = np.meshgrid(xr2, yr2)
    ax4.contourf(Xr, Yr, np.log((1-Xr)**2 + 100*(Yr-Xr**2)**2 + 1), levels=30, cmap='Reds', alpha=0.55)
    tr = np.array(ph_rosen)
    ax4.plot(tr[:,0], tr[:,1], 'b-', lw=1.2, alpha=0.7, label='Trayectoria')
    ax4.plot(tr[0,0], tr[0,1], 'gs', ms=9, label='Inicio')
    ax4.plot(1, 1, 'r*', ms=14, label='Mínimo (1,1)')
    ax4.set_title("Prueba 2: Trayectoria\nen Rosenbrock"); ax4.set_xlabel("x"); ax4.set_ylabel("y")
    ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3)

    # Beale — convergencia
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.semilogy(losses_beale, color='#FF9800', lw=2)
    ax5.set_title("Prueba 3: Beale\nConvergencia (log)")
    ax5.set_xlabel("Iteración"); ax5.set_ylabel("Pérdida (log)")
    ax5.grid(True, alpha=0.3)

    # Regresión lineal
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.plot(losses_linreg, color='#009688', lw=2)
    ax6.set_title("Prueba 4: Regresión Lineal\nPérdida por época")
    ax6.set_xlabel("Época"); ax6.set_ylabel("MSE")
    ax6.grid(True, alpha=0.3)

    # Logística — convergencia
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.plot(losses_log, color='#673AB7', lw=2)
    ax7.set_title("Prueba 5: Clasificación Logística\nConvergencia BCE")
    ax7.set_xlabel("Iteración"); ax7.set_ylabel("BCE Loss")
    ax7.grid(True, alpha=0.3)

    # Logística — frontera de decisión
    ax8 = fig.add_subplot(gs[2, 1])
    ax8.scatter(X_log[y_log==1, 0], X_log[y_log==1, 1], c='#2196F3', alpha=0.5, s=20, label='Clase 1')
    ax8.scatter(X_log[y_log==0, 0], X_log[y_log==0, 1], c='#E91E63', alpha=0.5, s=20, label='Clase 0')
    x_min, x_max = X_log[:,0].min()-0.5, X_log[:,0].max()+0.5
    if abs(w_log[1]) > 1e-10:
        xb = np.linspace(x_min, x_max, 100)
        ax8.plot(xb, -(w_log[0]*xb + w_log[2]) / w_log[1], 'k-', lw=2, label='Frontera')
    ax8.set_title("Prueba 5: Frontera de Decisión")
    ax8.set_xlabel("x₁"); ax8.set_ylabel("x₂")
    ax8.legend(fontsize=8); ax8.grid(True, alpha=0.3); ax8.set_xlim(x_min, x_max)

    # Comparación de learning rates
    ax9 = fig.add_subplot(gs[2, 2])
    for (lr, ll), col in zip(lr_results.items(), ['#F44336','#2196F3','#4CAF50','#FF9800']):
        ax9.semilogy(ll, color=col, lw=2, label=f"lr={lr}")
    ax9.set_title("Prueba 6: Learning Rates\n(Rosenbrock)")
    ax9.set_xlabel("Iteración"); ax9.set_ylabel("Pérdida (log)")
    ax9.legend(); ax9.grid(True, alpha=0.3)

    # Tabla de hiperparámetros
    ax10 = fig.add_subplot(gs[3, :])
    ax10.axis('off')
    headers = ["Prueba", "Función", "α (lr)", "β₁", "β₂", "ε", "Iters", "Inicio"]
    rows = [
        ["1", "Cuadrática",           "0.1",   "0.9", "0.999", "1e-8", "500",    "(-3, 4)"],
        ["2", "Rosenbrock",           "0.001", "0.9", "0.999", "1e-8", "10 000", "(-1.5, 2.5)"],
        ["3", "Beale",                "0.005", "0.9", "0.999", "1e-8", "5 000",  "(0.5, 0.5)"],
        ["4", "MSE Regresión",        "0.01",  "0.9", "0.999", "1e-8", "200 ép", "w=0"],
        ["5", "BCE Logístico",        "0.05",  "0.9", "0.999", "1e-8", "300",    "w=0"],
        ["6", "Rosenbrock (multi-lr)","Var.",  "0.9", "0.999", "1e-8", "3 000",  "(-1.5, 2.5)"],
    ]
    tbl = ax10.table(cellText=rows, colLabels=headers, cellLoc='center', loc='center',
                     bbox=[0, -0.1, 1, 1.1])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor('#1565C0'); cell.set_text_props(color='white', fontweight='bold')
        elif r % 2 == 0:
            cell.set_facecolor('#E3F2FD')
    ax10.set_title("Hiperparámetros por Prueba", fontweight='bold', pad=12)

    plt.savefig(out_path, bbox_inches='tight', dpi=130, facecolor='white')
    print(f"\n  Figura guardada → {out_path}")
    plt.close()

if __name__ == "__main__":
    print("\n" + "="*56)
    print("   PRUEBAS DEL OPTIMIZADOR ADAM")
    print("="*56)

    losses_quad,  ph_quad           = test_quadratic()
    losses_rosen, ph_rosen          = test_rosenbrock()
    losses_beale, _                 = test_beale()
    losses_linreg, w_lr, tw         = test_linear_regression()
    losses_log, X_log, y_log, w_log = test_logistic_regression()
    lr_results                      = test_hyperparameters()

    print("\n  Generando figura de resultados...")
    plot_all(losses_quad, ph_quad,
             losses_rosen, ph_rosen,
             losses_beale,
             losses_linreg,
             losses_log, X_log, y_log, w_log,
             lr_results)

    print("\n" + "="*56)
    print("   Todas las pruebas completadas exitosamente  OK")
    print("="*56 + "\n")
