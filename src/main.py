import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt

def add_bias(x):
    return np.hstack((np.ones((x.shape[0], 1)), x))

def calculate_ycalculate(w, x):
    y_calculate = np.dot(x, w)
    return np.round(y_calculate, 1)

def function_activate(y_calc):
    return np.where(y_calc >= 0, 1, 0)

def calculate_e(y_0, y_calc_f):
    return y_calc_f - y_0 

def calculate_delta_w(lamda, x, e):
    return -lamda * np.dot(x.T, e)



def plot_weights(weights_history, lr):
    plt.figure(figsize=(8,5))
    for i in range(weights_history.shape[1]):
        plt.plot(range(weights_history.shape[0]), weights_history[:, i], label=f"w{i}")
    plt.xlabel("Época")
    plt.ylabel("Valor del peso")
    plt.title(f"Evolución de pesos (λ = {lr})")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_errors(all_errors_history, K):
    plt.figure(figsize=(10,6))
    for lr, errors in all_errors_history.items():
        plt.plot(range(K), errors, label=f"λ = {lr}")
    plt.xlabel("Época")
    plt.ylabel("Error (Norma L2)")
    plt.title("Error vs Época para distintos valores de λ")
    plt.legend()
    plt.grid(True)
    plt.show()


def save_weights_summary(weights_summary, filename="initial_final_weights.csv"):
    df = pd.DataFrame(weights_summary)
    df.to_csv(filename, index=False)
    print("Dataset de pesos guardado correctamente.")



def main():
    dataset = pd.read_csv(r'src\data\dataset.csv')
    y_0 = dataset.iloc[:, -1].values
    x_raw = dataset.iloc[:, 0:-1].values
    
    x = add_bias(x_raw)
    
    lamdas = [1e-6, 1.0, 0.7, 0.3, 0.9]
    K = 50 
    
    all_errors_history = {} 
    weights_summary = []    
    
    for l in lamdas:
        n_columns = x.shape[1] 
        w = np.random.uniform(-1, 1, size=n_columns)
        w_initial = w.copy()
        
        errors_in_lambda = []
        weights_history = []   
        
        print(f"\nIniciando entrenamiento con Lambda: {l}")
        
        for epoca in range(K):
            weights_history.append(w.copy())  # guardar pesos
            
            # 1. Predicción
            y_calc = calculate_ycalculate(w, x)
            y_calc_f = function_activate(y_calc)

            # 2. Error
            e = calculate_e(y_0, y_calc_f)
            error_norm = np.linalg.norm(e)
            errors_in_lambda.append(error_norm)

            # 3. ΔW
            delta_w = calculate_delta_w(l, x, e)

            # 4. Actualizar pesos
            w = w + delta_w
        
        # Guardar historial errores
        all_errors_history[l] = errors_in_lambda

        # Graficar pesos de un SOLO para lambda
        if l == 1e-6:
            plot_weights(np.array(weights_history), l)

        # Guardar resumen de pesos
        weights_summary.append({
            'lambda': l,
            **{f'w{i}_init': round(w_initial[i], 4) for i in range(len(w_initial))},
            **{f'w{i}_final': round(w[i], 4) for i in range(len(w))},
            'error_final': round(error_norm, 4)
        })

        print(f"Pesos finales para lambda {l}: {w}")

    # Gráfica global de errores
    plot_errors(all_errors_history, K)

    #Guardar CSV
    save_weights_summary(weights_summary)


if __name__ == "__main__":
    main()
