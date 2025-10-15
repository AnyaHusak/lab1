import numpy as np
import matplotlib.pyplot as plt

PI = np.pi

# --- початкова функція ---
def f(x, n=3):
    return n * np.sin(n * PI * x)

# --- метод Сімпсона ---
def simpson(func, a, b, eps):
    N = 2000
    h = (b - a) / N
    x = np.linspace(a, b, N+1)
    fx = func(x)
    I_prev = (h/3) * (fx[0] + 4 * np.sum(fx[1:N:2]) + 2 * np.sum(fx[2:N-1:2]) + fx[N])

    while True:
        N *= 2
        h = (b - a) / N
        x = np.linspace(a, b, N+1)
        fx = func(x)
        I_curr = (h/3) * (fx[0] + 4 * np.sum(fx[1:N:2]) + 2 * np.sum(fx[2:N-1:2]) + fx[N])
        if abs(I_curr - I_prev) < eps:
            return I_curr
        I_prev = I_curr

# --- коефіцієнти Фур'є ---
def compute_a0(n, eps):
    return (1/PI) * simpson(lambda x: f(x, n), 0, PI, eps)

def compute_ak(k, n, eps):
    return (1/PI) * simpson(lambda x: f(x, n)*np.cos(k*x), 0, PI, eps)

def compute_bk(k, n, eps):
    return (1/PI) * simpson(lambda x: f(x, n)*np.sin(k*x), 0, PI, eps)

# --- часткова сума ---
def fourier_series(x, N, a0, ak, bk):
    s = a0/2
    for k in range(1, N+1):
        s += ak[k]*np.cos(k*x) + bk[k]*np.sin(k*x)
    return s

# --- головна програма ---
def main():
    eps = 1e-8
    N = 100
    n = 3

    a0 = compute_a0(n, eps)
    ak = [0]*(N+1)
    bk = [0]*(N+1)

    for k in range(1, N+1):
        ak[k] = compute_ak(k, n, eps)
        bk[k] = compute_bk(k, n, eps)

    # --- графік функції та часткової суми ряду ---
    x = np.linspace(0, 0.1, 1000)
    y_true = f(x, n)
    approx_val = [fourier_series(xi, N, a0, ak, bk) for xi in x]

    plt.figure(figsize=(10, 5))
    plt.plot(x, y_true, 'k', linewidth=2, label="f(x)")
    plt.plot(x, approx_val, 'r--', linewidth=2, label=f"Сума ряду (N={N})")
    plt.title("Функція та сума ряду Фур'є")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid()
    plt.show()

    # --- графіки a(k) та b(k) ---
    k_vals = np.arange(1, N+1)
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.stem(k_vals, [ak[k] for k in k_vals], basefmt=" ")
    plt.axhline(0, color='black', linewidth=1)
    plt.title("Коефіцієнти a(k)")
    plt.xlabel("k")
    plt.ylabel("a(k)")
    plt.grid()

    plt.subplot(1,2,2)
    plt.stem(k_vals, [bk[k] for k in k_vals], basefmt=" ")
    plt.axhline(0, color='black', linewidth=1)
    plt.title("Коефіцієнти b(k)")
    plt.xlabel("k")
    plt.ylabel("b(k)")
    plt.grid()

    plt.tight_layout()
    plt.show()

    # --- перевірка похибки ---
    f_val = f(x, n)
    approx_val = [fourier_series(xi, N, a0, ak, bk) for xi in x]
    error = np.linalg.norm(f_val - approx_val)/np.linalg.norm(f_val)*100
    print(f"Відносна похибка: {error:.6f}%")

    # --- збереження результатів ---
    with open("results.txt", "w", encoding="utf-8") as f_out:
        f_out.write(f"Порядок N = {N}\n")
        f_out.write(f"a0 = {a0:.6f}\n")
        for k in range(1, N+1):
            f_out.write(f"k={k}: a_k={ak[k]:.6f}, b_k={bk[k]:.6f}\n")
        f_out.write(f"\nВідносна похибка = {error:.6f}%\n")

    print("Результати збережено у файл results.txt")

if __name__ == "__main__":
    main()
