import matplotlib.pyplot as plt
import numpy as np
from sklift.metrics import uplift_by_percentile
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklift.metrics import uplift_at_k

def custom_uplift_by_percentile(y_true, uplift, treatment, 
                               kind='line', bins=10, string_percentiles=True, 
                               figsize=(10, 6), title=None):
    """
    Построение графика uplift по перцентилям.
    
    Аргументы:
        y_true: Бинарные целевые значения
        uplift: Прогнозируемые значения uplift
        treatment: Бинарные индикаторы воздействия
        kind: 'line' или 'bar'
        bins: Количество перцентильных корзин
        string_percentiles: Отображать ли перцентили в виде строк
        figsize: Размер рисунка (кортеж)
        title: Пользовательский заголовок для графика
    
    Возвращает:
        Рисунок matplotlib
    """
    
    # получаем данные по перцентилям, используя функцию из sklift
    df = uplift_by_percentile(
        y_true, uplift, treatment, strategy='overall',
        std=True, total=False, bins=bins, string_percentiles=False
    )
    
    # извлекаем перцентили из индекса DataFrame
    percentiles = df.index[:bins].values.astype(float)
    
    # извлекаем значения отклика для тестовой группы и их стандартные отклонения
    response_rate_trmnt = df.loc[percentiles, 'response_rate_treatment'].values
    std_trmnt = df.loc[percentiles, 'std_treatment'].values
    
    # извлекаем значения отклика для контрольной группы и их стандартные отклонения
    response_rate_ctrl = df.loc[percentiles, 'response_rate_control'].values
    std_ctrl = df.loc[percentiles, 'std_control'].values
    
    # извлекаем значения uplift и их стандартные отклонения
    uplift_score = df.loc[percentiles, 'uplift'].values
    std_uplift = df.loc[percentiles, 'std_uplift'].values
    
    # создаём график
    fig, ax = plt.subplots(figsize=figsize)
    
    if kind == 'line':
        # строим линейный график для тестовой группы с погрешностями
        ax.errorbar(
            percentiles, response_rate_trmnt, yerr=std_trmnt,
            linewidth=2, color='forestgreen', label='Отклик тестовой группы'
        )
        # строим линейный график для контрольной группы с погрешностями
        ax.errorbar(
            percentiles, response_rate_ctrl, yerr=std_ctrl,
            linewidth=2, color='orange', label='Отклик контрольной группы'
        )
        # строим линейный график для uplift с погрешностями
        ax.errorbar(
            percentiles, uplift_score, yerr=std_uplift,
            linewidth=2, color='red', label='Uplift'
        )
        # заполняем область между линиями тестовой и контрольной групп
        ax.fill_between(percentiles, response_rate_trmnt,
                        response_rate_ctrl, alpha=0.1, color='red')
        
        # добавляем горизонтальную линию на уровне 0, если есть отрицательные значения uplift
        if np.amin(uplift_score) < 0:
            ax.axhline(y=0, color='black', linewidth=1)
            
    elif kind == 'bar':
        # вычисляем ширину столбцов для столбчатой диаграммы
        width = percentiles[1] - percentiles[0] if len(percentiles) > 1 else 5
        bar_width = width * 0.35
        
        # строим столбцы для тестовой, контрольной групп и для uplift
        ax.bar(percentiles - bar_width, response_rate_trmnt, bar_width, 
               color='forestgreen', label='Отклик тестовой группы')
        ax.bar(percentiles, response_rate_ctrl, bar_width, 
               color='orange', label='Отклик контрольной группы')
        ax.bar(percentiles + bar_width, uplift_score, bar_width, 
               color='red', label='Uplift')
    
    # устанавливаем метки по оси X
    if string_percentiles:
        # создаём строковые метки для перцентилей (диапазоны)
        percentiles_str = [f"0-{percentiles[0]:.0f}"] + \
                          [f"{percentiles[i]:.0f}-{percentiles[i + 1]:.0f}" 
                           for i in range(len(percentiles) - 1)]
        ax.set_xticks(percentiles)
        ax.set_xticklabels(percentiles_str, rotation=45)
    else:
        # используем числовые значения перцентилей
        ax.set_xticks(percentiles)
    
    # устанавливаем подписи осей и заголовок
    ax.set_xlabel('Перцентиль')
    ax.set_ylabel('Уровень отклика / Uplift')
    
    # устанавливаем заголовок, если он предоставлен
    if title:
        ax.set_title(title)
  
    # добавляем легенду и сетку для улучшения читаемости
    ax.legend(loc='best')
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # оптимизируем расположение элементов на графике
    plt.tight_layout()
    return fig


def plot_feature_importance_cv(
    learner_factory,
    X,
    y,
    treatment_col='treatment',
    model_type='s',
    n_splits=3,
    random_state=42,
    n_repeats=5,
    title=None,
    top_n=None,
    figsize=(10, 6),
):
    """
    CV-версия визуализации вклада признаков uplift-модели.

    Для каждого фолда:
      - обучает learner через learner_factory()
      - считает permutation importance по Uplift@30% на валидационном фолде
    Возвращает средние и std по фолдам.

    Параметры:
        learner_factory: callable() -> необученный learner (BaseSClassifier/BaseTClassifier/BaseXClassifier)
        X: DataFrame с признаками; treatment передаётся отдельно
        y: Series/array таргета
        treatment_col: имя столбца treatment в X
        model_type: 's' | 't' | 'x'
        n_splits: число фолдов CV
        random_state: seed
        n_repeats: число повторов permutation importance
        title: заголовок графика
        top_n: показать только топ-N признаков
        figsize: размер графика
    """
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y).ravel()).reset_index(drop=True)
    treatment = X[treatment_col].values
    X = X.drop(columns=[treatment_col]).reset_index(drop=True)
    strat = (y.astype(str) + '_' + pd.Series(treatment).astype(str)).values

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    perm_list = []
    fi_model_list = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, strat)):
        X_tr, X_va = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        y_tr, y_va = y.iloc[tr_idx].values, y.iloc[va_idx].values
        t_tr, t_va = treatment[tr_idx], treatment[va_idx]

        X_tr_feat = X_tr
        X_va_feat = X_va

        learner = learner_factory()

        if model_type == 's':
            learner.fit(X=X_tr_feat.values, treatment=t_tr, y=y_tr)
            predict_fn = lambda X_: learner.predict(X_).squeeze()
        elif model_type == 't':
            learner.fit(X=X_tr_feat.values, treatment=t_tr, y=y_tr)
            predict_fn = lambda X_: learner.predict(np.asarray(X_)).squeeze()
        elif model_type == 'x':
            # простая propensity — доля treatment в train (можно заменить на модель)
            p_tr = np.full(len(X_tr_feat), t_tr.mean())
            p_va = np.full(len(X_va_feat), t_tr.mean())
            learner.fit(X=X_tr_feat.values, treatment=t_tr, y=y_tr, p=p_tr)
            predict_fn = lambda X_: learner.predict(X_, treatment=t_va, p=p_va).squeeze()
        else:
            raise ValueError("model_type должен быть 's', 't' или 'x'")

        # permutation importance по Uplift@30%
        def uplift30_scorer(estimator, X_perm, y_perm):
            pred = predict_fn(X_perm)
            return uplift_at_k(y_va, pred, t_va, k=0.3, strategy='overall')

        perm = permutation_importance(
            learner,
            X_va_feat,
            y_va,
            scoring=uplift30_scorer,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
        )
        perm_series = pd.Series(perm.importances_mean, index=X_va_feat.columns)
        perm_list.append(perm_series)

        # feature_importances_ базовой модели, если есть
        if model_type == 't':
            base_models = [
                learner.model_c,
                *learner.models_t.values(),
            ]
        else:
            models = getattr(learner, 'models', None)
            if isinstance(models, dict):
                base_models = list(models.values())[:1]
            elif isinstance(models, (list, tuple)):
                base_models = list(models[:1])
            elif models is not None:
                base_models = [models]
            else:
                base_models = []

        importances = [
            np.asarray(model.feature_importances_)
            for model in base_models
            if hasattr(model, 'feature_importances_')
        ]
        if importances:
            fi = np.mean(importances, axis=0)
            names = list(X_va_feat.columns)
            if len(fi) == len(names):
                fi_series = pd.Series(fi, index=names)
            elif len(fi) == len(names) + 1:
                fi_series = pd.Series(fi, index=names + ['treatment'])
            else:
                fi_series = pd.Series(fi, index=[f'f{i}' for i in range(len(fi))])
            fi_model_list.append(fi_series)

    # Усредняем по фолдам
    perm_df = pd.concat(perm_list, axis=1)
    perm_mean = perm_df.mean(axis=1).sort_values(ascending=False)
    perm_std = perm_df.std(axis=1)

    fi_mean = None
    fi_std = None
    if fi_model_list:
        fi_df = pd.concat(fi_model_list, axis=1)
        fi_mean = fi_df.mean(axis=1).sort_values(ascending=False)
        fi_std = fi_df.std(axis=1)

    # Рисуем
    if fi_mean is not None:
        fig, axes = plt.subplots(1, 2, figsize=(figsize[0] * 2, figsize[1]))
        fi_plot = fi_mean if top_n is None else fi_mean.head(top_n)
        fi_plot.sort_values().plot(kind='barh', ax=axes[0], color='skyblue', xerr=fi_std.loc[fi_plot.index])
        axes[0].set_title(title or f'Feature importance (CV, {n_splits} folds)')
        axes[0].set_xlabel('Importance (mean ± std)')

        perm_plot = perm_mean if top_n is None else perm_mean.head(top_n)
        perm_plot.sort_values().plot(kind='barh', ax=axes[1], color='salmon', xerr=perm_std.loc[perm_plot.index])
        axes[1].set_title('Permutation importance по Uplift@30% (CV)')
        axes[1].set_xlabel('Падение Uplift@30% (mean ± std)')
    else:
        fig, ax = plt.subplots(figsize=figsize)
        perm_plot = perm_mean if top_n is None else perm_mean.head(top_n)
        perm_plot.sort_values().plot(kind='barh', ax=ax, color='salmon', xerr=perm_std.loc[perm_plot.index])
        ax.set_title(title or f'Permutation importance по Uplift@30% (CV, {n_splits} folds)')
        ax.set_xlabel('Падение Uplift@30% (mean ± std)')

    plt.tight_layout()
    plt.show()

    return {
        'permutation_mean': perm_mean,
        'permutation_std': perm_std,
        'model_importance_mean': fi_mean,
        'model_importance_std': fi_std,
    }
def plot_feature_importance_(
    learner,
    X_val,
    y_val,
    treatment_val,
    model_type='s',
    n_repeats=5,
    random_state=42,
    title=None,
    top_n=None,
    figsize=(10, 6),
):
    """
    Универсальная функция для визуализации вклада признаков uplift-модели.

    Параметры:
        learner: обученная uplift-модель (BaseSClassifier / BaseTClassifier / BaseXClassifier)
        X_val: DataFrame с признаками (для S-learner — с treatment внутри, для T/X — без treatment)
        y_val: массив таргета
        treatment_val: массив флага воздействия
        model_type: 's', 't', 'x' — тип learner (влияет на способ predict)
        n_repeats: число повторов permutation importance
        random_state: random_state
        title: заголовок графика
        top_n: показать только топ-N признаков (None — все)
        figsize: размер графика
    """
    y_val_arr = np.asarray(y_val).ravel()
    treat_val_arr = np.asarray(treatment_val).ravel()

    # 1. Пытаемся достать базовую модель и её feature_importances_ (для RF/HGB)
    base_model = None
    models = getattr(learner, 'models', None)
    if models is not None:
        if isinstance(models, dict):
            base_model = list(models.values())[0]
        elif isinstance(models, (list, tuple)):
            base_model = models[0]
        else:
            base_model = models

    fi_rf = None
    if base_model is not None and hasattr(base_model, 'feature_importances_'):
        fi_rf = np.asarray(base_model.feature_importances_)

    # 2. Permutation importance по Uplift@30% — работает для любой модели
    def uplift30_scorer(estimator, X, y):
        if model_type == 's':
            pred = estimator.predict(X).squeeze()
        elif model_type == 't':
            pred = estimator.predict(X).squeeze()
        elif model_type == 'x':
            # для X-learner нужен propensity; если нет — используем predict без p
            try:
                pred = estimator.predict(X, treatment=treat_val_arr).squeeze()
            except TypeError:
                pred = estimator.predict(X).squeeze()
        else:
            pred = estimator.predict(X).squeeze()
        return uplift_at_k(y_val_arr, pred, treat_val_arr, k=0.3, strategy='overall')

    perm = permutation_importance(
        learner,
        X_val,
        y_val_arr,
        scoring=uplift30_scorer,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    perm_fi = pd.Series(perm.importances_mean, index=X_val.columns).sort_values(ascending=False)

    # 3. Если есть feature_importances_ — сопоставляем имена
    fi_model = None
    if fi_rf is not None:
        names = list(X_val.columns)
        if len(fi_rf) == len(names):
            fi_model = pd.Series(fi_rf, index=names).sort_values(ascending=False)
        elif len(fi_rf) == len(names) + 1:
            # causalml добавил treatment
            fi_model = pd.Series(fi_rf, index=names + ['treatment']).sort_values(ascending=False)
        else:
            fi_model = pd.Series(fi_rf, index=[f'f{i}' for i in range(len(fi_rf))]).sort_values(ascending=False)

    # 4. Рисуем два графика рядом (если есть fi_model) или один (permutation)
    if fi_model is not None:
        fig, axes = plt.subplots(1, 2, figsize=(figsize[0] * 2, figsize[1]))
        fi_plot = fi_model if top_n is None else fi_model.head(top_n)
        fi_plot.sort_values().plot(kind='barh', ax=axes[0], color='skyblue')
        axes[0].set_title(title or 'Feature importance (модель)')
        axes[0].set_xlabel('Importance')

        perm_plot = perm_fi if top_n is None else perm_fi.head(top_n)
        perm_plot.sort_values().plot(kind='barh', ax=axes[1], color='salmon')
        axes[1].set_title('Permutation importance (Uplift@30%)')
        axes[1].set_xlabel('Падение Uplift@30%')
    else:
        fig, ax = plt.subplots(figsize=figsize)
        perm_plot = perm_fi if top_n is None else perm_fi.head(top_n)
        perm_plot.sort_values().plot(kind='barh', ax=ax, color='salmon')
        ax.set_title(title or 'Permutation importance (Uplift@30%)')
        ax.set_xlabel('Падение Uplift@30%')

    plt.tight_layout()
    plt.show()

    return {'model_importance': fi_model, 'permutation_importance': perm_fi}
