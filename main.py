from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import pandas as pd
import numpy as np
import joblib
import os
import copy
import warnings
from sklearn.exceptions import ConvergenceWarning


def load_data(dataset_name, train_size=0.8, scale=True):
    if dataset_name == 'iris':
        dataset = load_iris()
        X = dataset.data
        y = dataset.target
        print('Iris')
    elif dataset_name == 'wine':
        dataset = load_wine()
        X = dataset.data
        y = dataset.target
        print('Wine')
    elif dataset_name in ['2_1', '2_2', '2_3']:
        dataset = pd.read_csv(f"{dataset_name}.csv", sep=";", header=None)
        X = dataset.iloc[:, :-1].values
        y = dataset.iloc[:, -1].values
    else:
        dataset = None
        print('Error')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, test_size=0.2, random_state=42
    )

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def eval_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)

    print('Train Accuracy: ', train_acc)
    print('Test Accuracy: ', test_acc)
    return train_acc, test_acc


# To do stron 2-7
def eval_params(ModelClass, base_params, param_name, param_values, X_train, X_test, y_train, y_test, cache_file=None):
    if cache_file and os.path.exists(cache_file):
        print(f"Wczytywanie zapisanych modeli z: {cache_file}")
        cached_data = joblib.load(cache_file)
        return cached_data['train_accuracy_list'], cached_data['test_accuracy_list'], cached_data['models'], cached_data.get('best_val')
    train_accuracy_list = []
    test_accuracy_list = []

    best_test_acc = -1
    models = {
        'low': None,
        'high': None,
        'best': None
    }
    best_val = None

    for i, val in enumerate(param_values):
        current_params = base_params.copy()
        current_params.update({param_name: val})
        model = ModelClass(**current_params)

        train_acc, test_acc = eval_model(model, X_train, y_train, X_test, y_test)

        train_accuracy_list.append(train_acc)
        test_accuracy_list.append(test_acc)

        if i == 0:
            models['low'] = model

        if i == len(param_values) - 1:
            models['high'] = model

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            models['best'] = model
            best_val = val

    if cache_file:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        print(f"Zapisywanie modeli do: {cache_file}")
        joblib.dump({
            'train_accuracy_list': train_accuracy_list,
            'test_accuracy_list': test_accuracy_list,
            'models': models,
            'best_val': best_val
        }, cache_file)

    return train_accuracy_list, test_accuracy_list, models, best_val


def plt_decision_boundary(model, X_train, X_test, y_train, y_test, title, ax):
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    h = .02

    X_combined = np.vstack((X_train, X_test))
    x_min, x_max = X_combined[:, 0].min() - 1, X_combined[:, 0].max() + 1
    y_min, y_max = X_combined[:, 1].min() - 1, X_combined[:, 1].max() + 1

    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.8)

    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap=cmap_bold,
               edgecolor='k', s=40, label='Train')
    ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=cmap_bold,
               edgecolor='k', marker='x', s=60, label='Test')

    ax.set_title(title)


def get_best_train_model(ModelClass, base_params, param_name, param_values, X_train, X_test, y_train, y_test,
                         cache_file=None):
    if cache_file and os.path.exists(cache_file):
        print(f"Wczytywanie zapisanego modelu z: {cache_file}")
        cached_data = joblib.load(cache_file)
        return cached_data['best_acc'], cached_data['best_model'], cached_data['best_param_val']

    best_acc = -1
    best_model = None
    best_param_val = None

    for val in param_values:
        current_params = base_params.copy()
        current_params.update({param_name: val})

        model = ModelClass(**current_params)

        train_acc, test_acc = eval_model(model, X_train, y_train, X_test, y_test)

        if train_acc > best_acc:
            best_acc = train_acc
            best_model = model
            best_param_val = val

    if cache_file and best_model is not None:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        print(f"Zapisywanie modelu do: {cache_file}")
        joblib.dump({
            'best_acc': best_acc,
            'best_model': best_model,
            'best_param_val': best_param_val
        }, cache_file)

    return best_acc, best_model, best_param_val


def plt_confusion_matrix(model, X_test, y_test, title, ax):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(title)


def plt_accuracy_curve(param_values, train_acc, test_acc, param_name, ax, log_scale=False):
    ax.plot(param_values, train_acc, marker='o', linestyle='-', color='blue', label='Train Accuracy')
    ax.plot(param_values, test_acc, marker='s', linestyle='--', color='orange', label='Test Accuracy')

    if log_scale:
        ax.set_xscale('log')

    ax.set_xlabel(param_name)
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.7)


def page_1():
    datasets = ['2_1', '2_2', '2_3']
    c_val = [0.01, 0.1, 1, 10, 100]
    neuron_val = [(5,), (10,), (30,), (50,)]

    fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(20, 15))

    for i, ds in enumerate(datasets):
        X_train, X_test, y_train, y_test = load_data(ds, train_size=0.8, scale=True)

        # SVM z kernelem linear
        svm_lin = {'kernel': 'linear'}
        acc_lin, model_lin, val = get_best_train_model(SVC, svm_lin, "C", c_val, X_train, X_test, y_train, y_test,
                                                       cache_file=f"saved_models/svm_linear_{ds}.joblib")
        title = f"SVM linear, acc: {acc_lin:.2f}, c val: {val}"
        plt_decision_boundary(model_lin, X_train, X_test, y_train, y_test, title, axes[i, 0])

        # SVM z kernelem rbf
        svm_rbf = {'kernel': 'rbf'}
        acc_rbf, model_rbf, val = get_best_train_model(SVC, svm_rbf, "C", c_val, X_train, X_test, y_train, y_test,
                                                       cache_file=f"saved_models/svm_rbf_{ds}.joblib")
        title = f"SVM rbf, Train acc: {acc_rbf:.2f}, c val: {val}"
        plt_decision_boundary(model_rbf, X_train, X_test, y_train, y_test, title, axes[i, 1])

        # MLP z aktywacja identity
        mlp_identity = {
            'activation': 'identity',
            'max_iter': 100000,
            'tol': 0,
            'n_iter_no_change': 100000,
            'solver': 'sgd',
            'random_state': 42
        }
        acc_identity, model_identity, val = get_best_train_model(MLPClassifier, mlp_identity, "hidden_layer_sizes"
                                                                 , neuron_val, X_train, X_test, y_train, y_test,
                                                                 cache_file=f"saved_models/mlp_identity_{ds}.joblib")
        title = f"MLP identity, Train acc: {acc_identity:.2f}, neurons: {val[0]}"
        plt_decision_boundary(model_identity, X_train, X_test, y_train, y_test, title, axes[i, 2])

        # MLP z aktywacja relu
        mlp_relu = {
            'activation': 'relu',
            'max_iter': 100000,
            'tol': 0,
            'n_iter_no_change': 100000,
            'solver': 'sgd',
            'random_state': 42
        }
        acc_relu, model_relu, val = get_best_train_model(MLPClassifier, mlp_relu, "hidden_layer_sizes"
                                                         , neuron_val, X_train, X_test, y_train, y_test,
                                                         cache_file=f"saved_models/mlp_relu_{ds}.joblib")
        title = f"MLP relu, Train acc: {acc_relu:.2f}, neurons: {val[0]}"
        plt_decision_boundary(model_relu, X_train, X_test, y_train, y_test, title, axes[i, 3])

    plt.tight_layout()
    plt.show()


def page_2_7(page_name, ModelClass, base_params, param_name, param_values, train_size, log_scale=False):
    datasets = ['2_2', '2_3']
    plt.close('all')

    fig = plt.figure(figsize=(15, 25))
    gs = fig.add_gridspec(6, 3)

    ds_layouts = [
        {
            'acc': fig.add_subplot(gs[0, :]),
            'db': [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])],
            'cm': [fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1]), fig.add_subplot(gs[2, 2])]
        },
        {
            'acc': fig.add_subplot(gs[3, :]),
            'db': [fig.add_subplot(gs[4, 0]), fig.add_subplot(gs[4, 1]), fig.add_subplot(gs[4, 2])],
            'cm': [fig.add_subplot(gs[5, 0]), fig.add_subplot(gs[5, 1]), fig.add_subplot(gs[5, 2])]
        }
    ]

    for i, ds in enumerate(datasets):
        layout = ds_layouts[i]
        
        X_train, X_test, y_train, y_test = load_data(ds, train_size=train_size, scale=True)

        c_file = f"saved_models/page2_7_{ModelClass.__name__}_{ds}_ts{train_size}_{param_name}.joblib"
        os.makedirs(os.path.dirname(c_file), exist_ok=True)
        train_acc, test_acc, models, best_val = eval_params(
            ModelClass, base_params, param_name, param_values, X_train, X_test, y_train, y_test, cache_file=c_file)

        ax_curve = layout['acc']

        plt_accuracy_curve(param_values, train_acc, test_acc, param_name, ax_curve, log_scale=log_scale)
        ax_curve.set_title(f"Dataset {ds} | {ModelClass.__name__} ({page_name}) - Dokładność", fontsize=14)

        plot_info = [
            ('low', 0, str(param_values[0])),
            ('best', 1, str(best_val)),
            ('high', 2, str(param_values[-1]))
        ]

        for key, col, val in plot_info:
            model = models[key]

            if val.startswith('(') and val.endswith(')'):
                clean_val = val.strip('(),')
            else:
                clean_val = val

            title = f"{key.capitalize()} {param_name} = {clean_val}"

            plt_decision_boundary(model, X_train, X_test, y_train, y_test, title, layout['db'][col])
            plt_confusion_matrix(model, X_test, y_test, title, layout['cm'][col])

    plt.suptitle(f"{page_name} - {ModelClass.__name__}", fontsize=18, y=0.99)
    plt.tight_layout()

    plt.show()

def page_8(train_sizes=[0.8, 0.2], optimal_neurons=[(15,), (5,)]):
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    dataset_name = '2_3'
    
    fig = plt.figure(figsize=(15, 21.2)) # Proporcje zbliżone do formatu A4
    gs = fig.add_gridspec(4, 3)
    
    acc_axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[2, :])]
    db_axes = [
        [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])],
        [fig.add_subplot(gs[3, 0]), fig.add_subplot(gs[3, 1]), fig.add_subplot(gs[3, 2])]
    ]
    
    for row_idx, (train_size, hidden_layer_sizes) in enumerate(zip(train_sizes, optimal_neurons)):
        if row_idx >= 2: break # Ograniczenie layoutu na sztywno do dwoch konfiguracji
        
        print(f"\n--- Eksperyment 4: Zbiór {dataset_name}, train_size: {train_size}, neurony: {hidden_layer_sizes} ---")
        X_train, X_test, y_train, y_test = load_data(dataset_name, train_size=train_size, scale=True)
        
        cache_file = f"saved_models/mlp_page8_{dataset_name}_{train_size}_{hidden_layer_sizes[0]}_100000.joblib"
        if os.path.exists(cache_file):
            print(f"Wczytywanie zapisanych wyników z: {cache_file}")
            data = joblib.load(cache_file)
            train_acc_list = data['train_acc_list']
            test_acc_list = data['test_acc_list']
            best_epoch = data['best_epoch']
            best_test_acc = data['best_test_acc']
            model_epoch_1 = data['model_epoch_1']
            model_epoch_best = data['model_epoch_best']
            model_epoch_last = data['model_epoch_last']
            results = data['results']
        else:
            # 1. Analiza procesu uczenia epoka po epoce
            model = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, activation='relu', solver='sgd', random_state=42)
            
            train_acc_list = []
            test_acc_list = []
            classes = np.unique(y_train)
            
            model_epoch_1 = None
            model_epoch_best = None
            model_epoch_last = None
            best_test_acc = -1
            best_epoch = -1
            
            max_epochs = 100000
            patience = 1000000
            no_improvement_count = 0
            
            for epoch in range(1, max_epochs + 1):
                model.partial_fit(X_train, y_train, classes=classes)
                
                tr_acc = accuracy_score(y_train, model.predict(X_train))
                te_acc = accuracy_score(y_test, model.predict(X_test))
                
                train_acc_list.append(tr_acc)
                test_acc_list.append(te_acc)
                
                if epoch == 1:
                    model_epoch_1 = copy.deepcopy(model)
                    
                if te_acc > best_test_acc:
                    best_test_acc = te_acc
                    best_epoch = epoch
                    model_epoch_best = copy.deepcopy(model)
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1
                    
                if epoch == max_epochs or no_improvement_count > patience:
                    model_epoch_last = copy.deepcopy(model)
                    break
                    
            # 10 razy z różnymi wagami
            results = []
            for i in range(10):
                m = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, activation='relu', solver='sgd', random_state=i)
                m_train_acc = []
                m_test_acc = []
                loc_best_test_acc = -1
                loc_best_train_acc_at_best_test = -1
                loc_best_epoch = -1
                loc_no_improv = 0
                
                for epoch in range(1, max_epochs + 1):
                    m.partial_fit(X_train, y_train, classes=classes)
                    t_tr = accuracy_score(y_train, m.predict(X_train))
                    t_te = accuracy_score(y_test, m.predict(X_test))
                    m_train_acc.append(t_tr)
                    m_test_acc.append(t_te)
                    
                    if t_te > loc_best_test_acc:
                        loc_best_test_acc = t_te
                        loc_best_train_acc_at_best_test = t_tr
                        loc_best_epoch = epoch
                        loc_no_improv = 0
                    else:
                        loc_no_improv += 1
                        
                    # if epoch == max_epochs or loc_no_improv > patience:
                    if epoch == max_epochs:
                        break
                        
                results.append({
                    'Próba': i+1,
                    'Acc Train (Epoka 1)': f"{m_train_acc[0]:.3f}",
                    'Acc Test (Epoka 1)': f"{m_test_acc[0]:.3f}",
                    'Acc Train (Najlepsza)': f"{loc_best_train_acc_at_best_test:.3f}",
                    'Acc Test (Najlepsza)': f"{loc_best_test_acc:.3f}",
                    'Info Najlepsza': loc_best_epoch,
                    'Acc Train (Ostatnia)': f"{m_train_acc[-1]:.3f}",
                    'Acc Test (Ostatnia)': f"{m_test_acc[-1]:.3f}"
                })

            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            print(f"Zapisywanie modeli do: {cache_file}")
            joblib.dump({
                'train_acc_list': train_acc_list,
                'test_acc_list': test_acc_list,
                'best_epoch': best_epoch,
                'best_test_acc': best_test_acc,
                'model_epoch_1': model_epoch_1,
                'model_epoch_best': model_epoch_best,
                'model_epoch_last': model_epoch_last,
                'results': results
            }, cache_file)

        # Wykres zmian accuracy
        ax_curve = acc_axes[row_idx]
        ax_curve.plot(range(1, len(train_acc_list) + 1), train_acc_list, label='Train Accuracy', color='blue')
        ax_curve.plot(range(1, len(test_acc_list) + 1), test_acc_list, label='Test Accuracy', color='orange')
        ax_curve.axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch})')
        ax_curve.set_title(f'Accuracy (train_size={train_size})')
        ax_curve.set_xlabel('Epoka')
        ax_curve.set_ylabel('Accuracy')
        ax_curve.legend()
        ax_curve.grid(True, linestyle=':', alpha=0.7)

        # Wizualizacja przebiegu granic decyzyjnych
        plt_decision_boundary(model_epoch_1, X_train, X_test, y_train, y_test, f"Epoka 1 (Test Acc: {test_acc_list[0]:.3f})", db_axes[row_idx][0])
        plt_decision_boundary(model_epoch_best, X_train, X_test, y_train, y_test, f"Najlepsza {best_epoch} (Test Acc: {best_test_acc:.3f})", db_axes[row_idx][1])
        plt_decision_boundary(model_epoch_last, X_train, X_test, y_train, y_test, f"Ostatnia {len(train_acc_list)} (Test Acc: {test_acc_list[-1]:.3f})", db_axes[row_idx][2])

        # 10 razy z różnymi wagami tabela
        print(f"\nTabela dla 10 uruchomień z różnymi wagami początkowymi (train_size: {train_size}):")
        df = pd.DataFrame(results)
        print(df.to_string(index=False))

    plt.suptitle(f"Eksperyment 4: Granice decyzyjne i proces uczenia MLP", fontsize=16, y=0.99)
    # plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.tight_layout()
    plt.show()

def page_10():
    print("\n--- Strona 10: Rzeczywiste zbiory danych ---")
    datasets = ['iris', 'wine']
    
    for ds_name in datasets:
        print(f"\nZbiór: {ds_name.upper()}")
        X_train, X_test, y_train, y_test = load_data(ds_name, train_size=0.8, scale=True)
        
        models = {
            'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
            'SVM (RBF, C=10)': SVC(kernel='rbf', C=10.0),
            'MLP (Relu)': MLPClassifier(hidden_layer_sizes=(15,), activation='relu', max_iter=2000, random_state=42)
        }
        
        results = []
        cache_file = f"saved_models/page10_{ds_name}.joblib"
        
        if os.path.exists(cache_file):
            print(f"Wczytywanie zapisanych danych dla zbioru {ds_name} z: {cache_file}")
            cached_data = joblib.load(cache_file)
            models = cached_data['models']
            results = cached_data['results']
        else:
            for i, (model_name, model) in enumerate(models.items()):
                model.fit(X_train, y_train)
                
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)
                
                tr_acc = accuracy_score(y_train, y_pred_train)
                te_acc = accuracy_score(y_test, y_pred_test)
                
                results.append({
                    'Zbiór': ds_name,
                    'Model': model_name,
                    'Train Acc': f"{tr_acc:.3f}",
                    'Test Acc': f"{te_acc:.3f}"
                })
            
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            print(f"Zapisywanie modeli do: {cache_file}")
            joblib.dump({'models': models, 'results': results}, cache_file)
            
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f"Macierze Omyłek dla zbioru {ds_name.upper()}")
        for i, (model_name, model) in enumerate(models.items()):
            plt_confusion_matrix(model, X_test, y_test, f"{model_name}, Test Acc: {results[i]['Test Acc']}", axes[i])
            
        plt.tight_layout()
        plt.show()
        
        df_results = pd.DataFrame(results)
        print(f"\nWyniki dla zbioru {ds_name.upper()} (Accuracy):")
        print(df_results.to_string(index=False))



#page_1()

knn_params = [1, 3, 5, 7, 9, 11, 15, 21]
svm_c_values = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
# mlp_neurons = [(2,), (5,), (10,), (20,), (30,), (50,)]
mlp_neurons = [(5,), (10,), (15,), (20,), (25,), (30,), (35,), (40,), (45,), (50,), (55,), (60,), (65,), (70,), (75,), (80,)]

base_svm = {'kernel': 'rbf'}
base_mlp = {
    'activation': 'relu',
    'max_iter': 100000,
    'tol': 0,
    'n_iter_no_change': 100000,
    'solver': 'sgd',
    'random_state': 42
}

# Generowanie wykresów dla stron od 2 do 7 wygląda tak
# page_2_7('Dowolna nazwa strony', ModelKlasyfikatora, parametry_bazowe, 'nazwa_parametru_zmieniajacego_sie'
# , wartosci tego parametru, podzial_zbioru)

# Strona 2 KNN
#page_2_7('Strona 2', KNeighborsClassifier, {}, 'n_neighbors', knn_params, 0.8)

# Strona 3 SVC RBF
#page_2_7('Strona 3', SVC, base_svm, 'C', svm_c_values, 0.8, log_scale=True)

# Strona 4 MLP RELU
# page_2_7('Strona 4', MLPClassifier, base_mlp, 'hidden_layer_sizes', mlp_neurons, 0.8)

# Train Set na 20%
# Strona 5 KNN
#page_2_7('Strona 5', KNeighborsClassifier, {}, 'n_neighbors', knn_params, 0.2)

# Strona 6 SVC RBF
# page_2_7('Strona 6', SVC, base_svm, 'C', svm_c_values, 0.2, log_scale=True)

# Strona 7 MLP RELU
# page_2_7('Strona 7', MLPClassifier, base_mlp, 'hidden_layer_sizes', mlp_neurons, 0.2)

page_8(train_sizes=[0.8, 0.2], optimal_neurons=[(15,), (5,)])

# page_10()
