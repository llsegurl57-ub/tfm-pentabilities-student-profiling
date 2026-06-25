import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Markdown
from pathlib import Path
import re


sns.set_theme(style="whitegrid")

# Map values to numbers for correlation analysis
sch_complexity_map = {
    'Very High Complexity': 3,
    'High Complexity': 2,
    'High-Mid Complexity': 1,
    'Low-Mid Complexity': 0,
}
treatment_group_map = {'Control': 0, 'Treatment': 1}

FEATURE_LABEL_MAP = {
    # Sociodemographic features
    'qst_born_spain_dum': 'Student born in Spain',
    'qst_gender': 'Gender',
    'qst_gender_Female': 'Female student',
    'qst_gender_Male': 'Male student',
    'qst_gender_Other': 'Other gender',
    'qst_survey_in_catalan': 'Survey in Catalan',
    'caregivers_max_education_ord': 'Highest caregiver education',
    'qst_caregivers_rel_q1_ord': 'Caregiver relationship: overall',
    'qst_caregivers_rel_q2_ord': 'Caregiver relationship: conflict',
    'qst_caregivers_rel_q3_ord': 'Caregiver relationship: feeling loved',
    'qst_careg_born_spain_dum': 'Caregiver born in Spain',
    'qst_hh_socioecon_index_bl': 'Household socioeconomic index',
    'qst_hh_numpeople_topcoded': 'Household size',
    'qst_hh_numbedroom_bl': 'Number of bedrooms in household',
    'qst_hh_hascomputer_bl': 'Computer at home',
    'qst_hh_hasheater_bl': 'Heater at home',
    'qst_hh_hastablet_bl': 'Tablet at home',
    'aggreg_tot_stud_class': 'Class size',
    'sch_complexity': 'School complexity',
    'sch_complexity_ord': 'School complexity',

    # Socioemotional features
    'qst_bessi45_coop_bl': 'Cooperation (BESSI)',
    'qst_bessi45_emotman_bl': 'Emotional management (BESSI)',
    'qst_bessi45_innov_bl': 'Innovation (BESSI)',
    'qst_bessi45_selfman_bl': 'Self-management (BESSI)',
    'qst_bessi45_soceng_bl': 'Social engagement (BESSI)',
    'qst_bfi30_agree_bl': 'Agreeableness (BFI)',
    'qst_bfi30_consc_bl': 'Conscientiousness (BFI)',
    'qst_bfi30_extra_bl': 'Extraversion (BFI)',
    'qst_bfi30_openmi_bl': 'Open-mindedness (BFI)',
    'qst_bfi30_posemot_bl': 'Positive emotionality (BFI)',
    'qst_epoch_connec_bl': 'Connectedness (EPOCH)',
    'qst_epoch_engag_bl': 'Engagement (EPOCH)',
    'qst_epoch_happin_bl': 'Happiness (EPOCH)',
    'qst_epoch_opti_bl': 'Optimism (EPOCH)',
    'qst_epoch_persev_bl': 'Perseverance (EPOCH)',
    'qst_eyestest_score_bl': 'Emotion recognition (RMET)',
}

def _get_feature_label(feature_name, feature_label_map=None):
    """Return a thesis-friendly label while keeping raw modeling columns unchanged."""
    label_map = FEATURE_LABEL_MAP.copy()
    if feature_label_map is not None:
        label_map.update(feature_label_map)
    if feature_name in label_map:
        return label_map[feature_name]

    bedroom_prefix = 'qst_hh_numbedroom_bl_'
    if feature_name.startswith(bedroom_prefix):
        bedroom_count = feature_name[len(bedroom_prefix):]
        if bedroom_count.endswith('.0') and bedroom_count[:-2].isdigit():
            bedroom_count = bedroom_count[:-2]
        bedroom_noun = 'bedroom' if bedroom_count == '1' else 'bedrooms'
        return f'{bedroom_count} {bedroom_noun} at home'

    return feature_name

def encode_sch_complexity(series):
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    return series.map(sch_complexity_map).astype(float)

def encode_treatment_group(series):
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    return series.map(treatment_group_map).astype(float)

def prepare_correlation_frame(df_input):
    """Convert small-cardinality text/categorical columns into numeric form for correlation plots."""
    df_corr = df_input.copy()
    if isinstance(df_corr, pd.DataFrame):
        df_corr = df_corr.loc[:, ~df_corr.columns.duplicated(keep='first')]

    if 'treat_grade' in df_corr.columns:
        df_corr['treatment_group'] = encode_treatment_group(df_corr['treat_grade'])
        df_corr = df_corr.drop('treat_grade', axis=1, errors='ignore')

    if 'sch_complexity' in df_corr.columns:
        df_corr['sch_complexity'] = encode_sch_complexity(df_corr['sch_complexity'])

    yes_no_map = {
        "yes": 1, "y": 1, "true": 1, "si": 1, "sí": 1, "yes_no": 1,
        "no": 0, "n": 0, "false": 0
    }

    ordinal_maps = [
        {
            "very poor": 0, "poor": 1, "reasonable": 2, "good": 3, "excellent": 4,
        },
        {
            "not at all": 0, "a very little bit": 1, "a little": 2, "a reasonable amount": 3, "a lot": 4, "extremely so": 5,
        },
        {
            "never": 0, "rarely": 1, "sometimes": 2, "often": 3, "always": 4,
        },
        {
            "strongly disagree": 0, "disagree": 1, "neither agree nor disagree": 2, "agree": 3, "strongly agree": 4,
        },
        {
            "very low": 0, "low": 1, "medium": 2, "high": 3, "very high": 4,
        },
    ]

    numeric_like_pattern = r'^[+-]?\d+(?:\.\d+)?\+?$'
    leading_number_pattern = r'^\s*(\d+)'

    for col in df_corr.columns:
        series = df_corr[col]
        # Ignore columns already numeric
        if pd.api.types.is_numeric_dtype(series):
            continue

        non_null = series.dropna()
        if non_null.empty:
            continue

        text = non_null.astype(str).str.strip()
        lower = text.str.lower()
        unique_values = set(lower.unique())

        if unique_values <= set(yes_no_map):
            df_corr[col] = lower.map(yes_no_map).astype(float)
            continue

        mapped_ordinal = False
        for ordinal_map in ordinal_maps:
            if unique_values <= set(ordinal_map):
                df_corr[col] = lower.map(ordinal_map).astype(float)
                mapped_ordinal = True
                break
        if mapped_ordinal:
            continue

        if text.str.match(numeric_like_pattern).all():
            df_corr[col] = pd.to_numeric(text.str.rstrip('+'), errors='coerce')
            continue

        if text.str.match(leading_number_pattern).all():
            df_corr[col] = pd.to_numeric(text.str.extract(leading_number_pattern, expand=False), errors='coerce')
            continue

    return df_corr

def analyze_missingness(df, title_suffix=""):
    """Check missing data and plot missingness matrix if there are missing values."""
    print("\n--- Missing Data ---")
    missing_pct = df.isna().mean().mul(100).sort_values(ascending=False)
    display(pd.DataFrame({"Missing %": missing_pct}))

    if df.isna().sum().sum() > 0:
        try:
            import missingno as msno
        except ImportError:
            import sys
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "missingno"])
            import missingno as msno
        plt.figure(figsize=(10, 4))
        df_ordered = df[missing_pct.index]
        msno.matrix(df_ordered, sparkline=False, figsize=(10, 4), fontsize=10)
        plt.show()

def plot_correlation_heatmap(df, num_cols, title_suffix="", split_by_treat=False, feature_label_map=None):
    """Compute and plot Spearman correlation heatmaps."""
    if len(num_cols) <= 1:
        return

    print("\n--- Correlation Heatmap ---")
    if not split_by_treat:
        plt.figure(figsize=(10, 8))
        corr = df[num_cols].corr(method='spearman')
        corr = corr.rename(
            index=lambda col: _get_feature_label(col, feature_label_map),
            columns=lambda col: _get_feature_label(col, feature_label_map)
        )
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
        plt.show()
    else:
        # Expecting treat_grade/treatment_group to exist in df
        treat_col = 'treat_grade' if 'treat_grade' in df.columns else ('treatment_group' if 'treatment_group' in df.columns else None)
        if treat_col is None:
            # Fallback to single plot
            plot_correlation_heatmap(df, num_cols, title_suffix, split_by_treat=False, feature_label_map=feature_label_map)
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Control
        df_control = df[df[treat_col].isin(['Control', 0])]
        if not df_control.empty:
            corr_c = df_control[num_cols].corr(method='spearman')
            corr_c = corr_c.rename(
                index=lambda col: _get_feature_label(col, feature_label_map),
                columns=lambda col: _get_feature_label(col, feature_label_map)
            )
            mask_c = np.triu(np.ones_like(corr_c, dtype=bool))
            sns.heatmap(corr_c, mask=mask_c, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax1)

        # Treatment
        df_treat = df[df[treat_col].isin(['Treatment', 1])]
        if not df_treat.empty:
            corr_t = df_treat[num_cols].corr(method='spearman')
            corr_t = corr_t.rename(
                index=lambda col: _get_feature_label(col, feature_label_map),
                columns=lambda col: _get_feature_label(col, feature_label_map)
            )
            mask_t = np.triu(np.ones_like(corr_t, dtype=bool))
            sns.heatmap(corr_t, mask=mask_t, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax2)
        
        plt.tight_layout()
        plt.show()

def plot_categorical_distributions(df, cat_cols):
    """Plot bar charts for categorical columns."""
    if not cat_cols:
        return
    print("\n--- Categorical Distributions ---")
    n_cols = 3
    n_rows = int(np.ceil(len(cat_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten() if n_rows > 1 or n_cols > 1 else [axes]
    for i, col in enumerate(cat_cols):
        val_counts = df[col].value_counts(dropna=False).head(10)
        sns.barplot(x=val_counts.values, y=val_counts.index.astype(str), hue=val_counts.index.astype(str), ax=axes[i], palette="viridis", legend=False)
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    plt.show()

def plot_numerical_distributions(df, num_cols, split_by_treat=False):
    """Plot histograms or boxplots split by treatment."""
    if not num_cols:
        return
    print("\n--- Numerical Distributions ---")
    n_cols = 3
    n_rows = int(np.ceil(len(num_cols) / n_cols))
    
    treat_col = 'treat_grade' if 'treat_grade' in df.columns else ('treatment_group' if 'treatment_group' in df.columns else None)
    
    if split_by_treat and treat_col is not None:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_rows > 1 or n_cols > 1 else [axes]
        for i, col in enumerate(num_cols):
            sns.boxplot(data=df, x=treat_col, y=col, ax=axes[i], palette='Set2')
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')
    else:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten() if n_rows > 1 or n_cols > 1 else [axes]
        for i, col in enumerate(num_cols):
            sns.histplot(df[col].dropna(), kde=True, ax=axes[i], color='skyblue')
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')
            
    plt.tight_layout()
    plt.show()

def analyze_treatment_correlation(df_targets, target_cols, title_suffix=""):
    """Calculate and plot correlation of targets with treatment status."""
    df_targets_corr = df_targets.copy()
    treat_col = 'treat_grade' if 'treat_grade' in df_targets_corr.columns else ('treatment_group' if 'treatment_group' in df_targets_corr.columns else None)
    if treat_col is None:
        print("Error: Treatment column not found in DataFrame.")
        return
        
    df_targets_corr['treat_binary'] = df_targets_corr[treat_col].isin(['Treatment', 1]).astype(int)
    
    # Calculate correlations
    cols_to_corr = [c for c in target_cols if c in df_targets_corr.columns]
    if not cols_to_corr:
        print("No target columns available for correlation.")
        return
        
    pearson_corr = df_targets_corr[['treat_binary'] + cols_to_corr].corr(method='pearson')
    spearman_corr = df_targets_corr[['treat_binary'] + cols_to_corr].corr(method='spearman')
    
    treat_corr_df = pd.DataFrame({
        'Pearson Correlation': pearson_corr['treat_binary'].drop('treat_binary'),
        'Spearman Correlation': spearman_corr['treat_binary'].drop('treat_binary')
    }).sort_values(by='Spearman Correlation', key=abs, ascending=False)
    
    display(Markdown(f"### Correlation of Target Outcomes with Treatment Status (Treatment=1, Control=0): {title_suffix}"))
    display(treat_corr_df)
    
    plt.figure(figsize=(6, max(3, len(cols_to_corr) * 0.8)))
    sns.heatmap(
        treat_corr_df,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        vmin=-0.2,
        vmax=0.2,
        cbar=True,
        linewidths=0.5
    )
    plt.tight_layout()
    plt.show()

def compare_treatment_groups(df_targets, core_targets):
    """Compute descriptive statistics and hypothesis tests (t-test, Mann-Whitney U, Cohen's d)."""
    from scipy import stats
    comparison_results = []
    
    treat_col = 'treat_grade' if 'treat_grade' in df_targets.columns else ('treatment_group' if 'treatment_group' in df_targets.columns else None)
    if treat_col is None:
        print("Error: Treatment column not found in DataFrame.")
        return
        
    for item in core_targets:
        if len(item) == 3:
            col, label, group_type = item
        else:
            col, label = item
            group_type = "Outcome"
            
        if col not in df_targets.columns:
            continue
            
        control_vals = df_targets[df_targets[treat_col].isin(['Control', 0])][col].dropna()
        treat_vals = df_targets[df_targets[treat_col].isin(['Treatment', 1])][col].dropna()
        
        if len(control_vals) < 5 or len(treat_vals) < 5:
            continue
            
        mean_c, sd_c = control_vals.mean(), control_vals.std()
        mean_t, sd_t = treat_vals.mean(), treat_vals.std()
        med_c, med_t = control_vals.median(), treat_vals.median()
        
        # Welch's t-test
        t_stat, t_pval = stats.ttest_ind(treat_vals, control_vals, equal_var=False)
        
        # Mann-Whitney U test
        u_stat, u_pval = stats.mannwhitneyu(treat_vals, control_vals, alternative='two-sided')
        
        # Cohen's d
        n_c, n_t = len(control_vals), len(treat_vals)
        pooled_sd = np.sqrt(((n_c - 1) * sd_c**2 + (n_t - 1) * sd_t**2) / (n_c + n_t - 2))
        cohen_d = (mean_t - mean_c) / pooled_sd if pooled_sd > 0 else 0
        
        comparison_results.append({
            'Variable': label,
            'Group': group_type,
            'Control N': n_c,
            'Control Mean (Med)': f"{mean_c:.3f} ({med_c:.3f})",
            'Treatment N': n_t,
            'Treatment Mean (Med)': f"{mean_t:.3f} ({med_t:.3f})",
            'Welch t-test p-val': f"{t_pval:.4e}" if t_pval < 0.001 else f"{t_pval:.4f}",
            'Mann-Whitney p-val': f"{u_pval:.4e}" if u_pval < 0.001 else f"{u_pval:.4f}",
            "Cohen's d": f"{cohen_d:.3f}"
        })
        
    comparison_df = pd.DataFrame(comparison_results)
    display(Markdown("### Summary of Statistical Comparisons between Treatment and Control Groups"))
    display(comparison_df)
    return comparison_df

def plot_treatment_distributions(df_targets, core_targets, save_dir=None, filename_prefix="treatment_distributions", axis_label_fontsize=14, legend_fontsize=14):
    """Plot side-by-side histograms/kde and boxplots comparing treatment vs control."""
    treat_col = 'treat_grade' if 'treat_grade' in df_targets.columns else ('treatment_group' if 'treatment_group' in df_targets.columns else None)
    if treat_col is None:
        print("Error: Treatment column not found in DataFrame.")
        return
        
    # Standardize label group to Control / Treatment strings
    df_plot = df_targets.copy()
    if pd.api.types.is_numeric_dtype(df_plot[treat_col]):
        df_plot[treat_col] = df_plot[treat_col].map({0: 'Control', 1: 'Treatment'})
        
    colors = {'Control': '#2E8B57', 'Treatment': '#FF7F50'}
    x_axis_limits = {'absent_eoy_tot_el': (0, 300), 'qst_pctch11_avg_diff': (-3, 3)}
    valid_targets = [item for item in core_targets if item[0] in df_plot.columns]
    
    if not valid_targets:
        return
        
    fig, axes = plt.subplots(len(valid_targets), 2, figsize=(14, 5 * len(valid_targets)))
    if len(valid_targets) == 1:
        axes = np.expand_dims(axes, axis=0)
        
    for i, item in enumerate(valid_targets):
        col, label = item[0], item[1]
        
        # Density / Hist
        sns.histplot(data=df_plot, x=col, hue=treat_col, kde=True, ax=axes[i, 0], palette=colors, stat='density', common_norm=False, alpha=0.4)
        legend = axes[i, 0].get_legend()
        if legend is not None:
            legend.set_title(None)
            for text in legend.get_texts():
                text.set_fontsize(legend_fontsize)
        if col in x_axis_limits:
            axes[i, 0].set_xlim(x_axis_limits[col])
        axes[i, 0].set_xlabel(label, fontsize=axis_label_fontsize)
        axes[i, 0].set_ylabel("Density", fontsize=axis_label_fontsize)
        
        # Boxplot
        sns.boxplot(data=df_plot, x=treat_col, y=col, hue=treat_col, ax=axes[i, 1], palette=colors, legend=False)
        axes[i, 1].set_xlabel("")
        axes[i, 1].set_ylabel(label, fontsize=axis_label_fontsize)
        
    plt.tight_layout()
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_dir / f"{filename_prefix}.png", dpi=300, bbox_inches="tight")
    plt.show()

def plot_individual_treatment_distributions(df_targets, core_targets, save_dir=None, filename_prefix="treatment_distribution", axis_label_fontsize=14, legend_fontsize=14):
    """Plot separate figures for the histogram/kde and the boxplot of each target outcome comparing treatment vs control."""
    treat_col = 'treat_grade' if 'treat_grade' in df_targets.columns else ('treatment_group' if 'treatment_group' in df_targets.columns else None)
    if treat_col is None:
        print("Error: Treatment column not found in DataFrame.")
        return
        
    # Standardize label group to Control / Treatment strings
    df_plot = df_targets.copy()
    if pd.api.types.is_numeric_dtype(df_plot[treat_col]):
        df_plot[treat_col] = df_plot[treat_col].map({0: 'Control', 1: 'Treatment'})
        
    colors = {'Control': '#2E8B57', 'Treatment': '#FF7F50'}
    x_axis_limits = {'absent_eoy_tot_el': (0, 300), 'qst_pctch11_avg_diff': (-3, 3)}
    valid_targets = [item for item in core_targets if item[0] in df_plot.columns]
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    for item in valid_targets:
        col, label = item[0], item[1]
        safe_label = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        
        # 1. Density / Hist Figure
        fig, ax_plot = plt.subplots(figsize=(8, 5))
        ax = sns.histplot(data=df_plot, x=col, hue=treat_col, kde=True, ax=ax_plot, palette=colors, stat='density', common_norm=False, alpha=0.4)
        legend = ax.get_legend()
        if legend is not None:
            legend.set_title(None)
            for text in legend.get_texts():
                text.set_fontsize(legend_fontsize)
        if col in x_axis_limits:
            ax.set_xlim(x_axis_limits[col])
        ax.set_xlabel(label, fontsize=axis_label_fontsize)
        ax.set_ylabel("Density", fontsize=axis_label_fontsize)
        plt.tight_layout()
        if save_dir is not None:
            fig.savefig(save_dir / f"{filename_prefix}_{safe_label}_histogram.png", dpi=300, bbox_inches="tight")
        plt.show()
        
        # 2. Boxplot Figure
        fig, ax_plot = plt.subplots(figsize=(6, 5))
        sns.boxplot(data=df_plot, x=treat_col, y=col, hue=treat_col, ax=ax_plot, palette=colors, legend=False)
        ax_plot.set_xlabel("")
        ax_plot.set_ylabel(label, fontsize=axis_label_fontsize)
        plt.tight_layout()
        if save_dir is not None:
            fig.savefig(save_dir / f"{filename_prefix}_{safe_label}_boxplot.png", dpi=300, bbox_inches="tight")
        plt.show()

def analyze_target_relationships(df_targets, target_cols):
    """Analyze relationships (missingness, correlations, pairwise distributions) between final target outcomes."""
    target_compare = df_targets[[c for c in target_cols if c in df_targets.columns]].copy()
    
    print("Missingness summary for final targets:")
    missing_summary = pd.DataFrame({
        "Missing %": target_compare.isna().mean().mul(100),
        "Missing count": target_compare.isna().sum(),
        "Observed count": target_compare.notna().sum(),
    })
    display(missing_summary)
    
    # Missingness patterns
    pattern_cols = {f"{c}_missing": target_compare[c].isna() for c in target_compare.columns}
    pattern_summary = pd.DataFrame(pattern_cols)
    pattern_counts = pattern_summary.value_counts().reset_index(name="count")
    
    def get_pattern_name(row):
        miss = [row[c] for c in pattern_summary.columns]
        if all(miss):
            return "all missing"
        if not any(miss):
            return "all observed"
        names = [c.replace("_missing", "") for c in pattern_summary.columns if row[c]]
        return "missing: " + ", ".join(names)
        
    pattern_counts["pattern"] = pattern_counts.apply(get_pattern_name, axis=1)
    display(pattern_counts[["pattern", "count"]])
    
    all_missing_count = (target_compare.isna().all(axis=1)).sum()
    all_missing_pct = all_missing_count / len(target_compare) * 100
    print(f"Students missing all final targets: {all_missing_count} ({all_missing_pct:.2f}%)")
    
    if target_compare.isna().any().any():
        try:
            import missingno as msno
        except ImportError:
            import sys
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "missingno"])
            import missingno as msno
        plt.figure(figsize=(10, 4))
        msno.matrix(target_compare, sparkline=False, figsize=(10, 4), fontsize=10)
        plt.show()
        
    complete_cases = target_compare.dropna()
    print(f"Complete cases for correlation: {len(complete_cases)}")
    if len(complete_cases) > 1:
        corr_spearman = complete_cases.corr(method="spearman")
        corr_pearson = complete_cases.corr(method="pearson")
        
        print("\nSpearman correlation matrix:")
        display(corr_spearman)
        print("Pearson correlation matrix:")
        display(corr_pearson)
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(corr_spearman, annot=True, fmt=".3f", cmap="coolwarm", center=0, square=True)
        plt.show()
        
        plt.show()
    else:
        print("Not enough complete rows to compute correlation.")

def run_unified_predictive_modeling(
    df_modeling,
    target_col,
    target_label,
    group_name,
    feature_set_name,
    feature_names,
    target_type='classification',
    class_labels=None,
    positive_rule_label=None,
    feature_label_map=None,
    positive_class=1,
    output_dir=None,
):
    """Trains a Random Forest classifier on a specific group and feature set, computes metrics, and generates SHAP plots."""
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        ConfusionMatrixDisplay,
        f1_score,
        precision_score,
        recall_score,
    )
    import shap

    if output_dir is not None:
        from pathlib import Path

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        figure_prefix = "_".join(
            str(value).strip().lower().replace(" ", "_")
            for value in (feature_set_name, target_label)
        )

    group_display = "Pooled" if group_name is None or group_name == "Pooled" else f"{group_name} Group"
    display(Markdown(f"### --- {target_label} Prediction ({feature_set_name} Features): {group_display} ---"))

    # Filter group when requested. Pooled models use all available students.
    if group_name is None or group_name == "Pooled":
        df_group = df_modeling.copy()
        group_name = "Pooled"
    else:
        df_group = df_modeling[df_modeling['treat_grade'] == group_name].copy()
    
    # Drop rows where target is missing
    df_group = df_group.dropna(subset=[target_col]).copy()
    print(f"Available group samples: {df_group.shape[0]}")
    
    X = df_group[feature_names]
    
    if target_type != 'classification':
        raise ValueError("run_unified_predictive_modeling now supports classification targets only.")

    if class_labels is None:
        class_labels = ["Decreased/No Change", "Improved"]
    if positive_rule_label is None:
        positive_rule_label = "1 if improved (>0), 0 otherwise"
    if positive_class not in [0, 1]:
        raise ValueError("positive_class must be 0 or 1.")

    # Binarize: 1 if target value is positive, 0 otherwise.
    y = (df_group[target_col] > 0).astype(int)
    print(f"Classification target binarized: {positive_rule_label}.")
    print(f"Class distribution: {y.value_counts().to_dict()}")
        
    # Train/Test Split by classroom
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, groups=df_group['classid']))
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    X_test_display = X_test.rename(columns=lambda col: _get_feature_label(col, feature_label_map))
    
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, pos_label=positive_class, zero_division=0)
    precision = precision_score(y_test, y_pred, pos_label=positive_class, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=positive_class, zero_division=0)
    print("\n--- Classifier Performance ---")
    print(f"  Classification Accuracy: {accuracy:.4%}")
    print(f"  Positive-Class Recall: {recall:.4%}")
    print(f"  Positive-Class Precision: {precision:.4%}")
    print(f"  Positive-Class F1: {f1:.4%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=[0, 1], target_names=class_labels, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    positive_test_cases = int((y_test == positive_class).sum())
    positive_correct = int(cm[positive_class, positive_class])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(cmap='Blues', ax=ax)
    plt.grid(False)
    if output_dir is not None:
        fig.savefig(
            output_dir / f"{figure_prefix}_confusion_matrix.png",
            dpi=300,
            bbox_inches='tight',
        )
    plt.show()
        
    # Generate SHAP Values and Plots
    print("\nGenerating SHAP Summary Plots...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Extract the correct SHAP values array for plotting
    if isinstance(shap_values, list):
        shap_vals_to_plot = shap_values[positive_class]
    elif hasattr(shap_values, 'shape') and len(shap_values.shape) == 3:
        shap_vals_to_plot = shap_values[:, :, positive_class]
    else:
        shap_vals_to_plot = shap_values
        
    # Plot Beeswarm Summary
    plt.figure(figsize=(10, 5))
    shap.summary_plot(shap_vals_to_plot, X_test_display, show=False)
    plt.gca().set_xlabel('SHAP value')
    plt.tight_layout()
    if output_dir is not None:
        plt.savefig(
            output_dir / f"{figure_prefix}_shap_beeswarm.png",
            dpi=300,
            bbox_inches='tight',
        )
    plt.show()
    
    # Plot Bar Importance Summary
    plt.figure(figsize=(10, 5))
    shap.summary_plot(shap_vals_to_plot, X_test_display, plot_type='bar', show=False)
    plt.gca().set_xlabel('mean(|SHAP value|)')
    plt.tight_layout()
    if output_dir is not None:
        plt.savefig(
            output_dir / f"{figure_prefix}_shap_importance.png",
            dpi=300,
            bbox_inches='tight',
        )
    plt.show()
    
    return {
        'Outcome': target_label,
        'Group': group_name,
        'Feature Set': feature_set_name,
        'N Total': len(y),
        'N Test': len(y_test),
        'Positive Test Cases': positive_test_cases,
        'Classification Accuracy': accuracy,
        'Positive-Class Recall': recall,
        'Positive-Class Precision': precision,
        'Positive-Class F1': f1,
        'True Negatives': int(tn),
        'False Positives': int(fp),
        'False Negatives': int(fn),
        'True Positives': positive_correct,
    }


def run_kmeans_elbow(
    df_prepared,
    k_range=range(2, 11),
    title="K-Means Elbow",
    save_dir=None,
    filename_prefix=None,
):
    """Fits K-Means for each k, computes WCSS and silhouette score, and plots both curves."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    import matplotlib.pyplot as plt
    from pathlib import Path
    import re
    
    wcss = []
    silhouette_scores = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(df_prepared)
        wcss.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(df_prepared, labels))
            
    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(k_range, wcss, marker='x', linestyle='-', color='purple', label='WCSS (Elbow)')
    ax1.set_xlabel('Number of clusters (k)')
    ax1.set_ylabel('Inertia (WCSS)', color='purple')
    ax1.tick_params(axis='y', labelcolor='purple')

    ax2 = ax1.twinx()
    ax2.plot(k_range, silhouette_scores, marker='o', linestyle='-', color='green', label='Silhouette Score')
    ax2.set_ylabel('Silhouette Score', color='green')
    ax2.tick_params(axis='y', labelcolor='green')

    lines = ax1.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels)
    plt.tight_layout()
    if save_dir is not None:
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = filename_prefix or re.sub(r"[^A-Za-z0-9_-]+", "_", title.strip()).strip("_").lower()
        plt.savefig(output_dir / f"{prefix}.png", dpi=300, bbox_inches="tight")
    plt.show()
    
    return wcss, silhouette_scores


def run_kmeans_final(df_prepared, optimal_k, random_state=42):
    """Fits final K-Means model, runs UMAP projection to 2D, and returns cluster labels and UMAP embeddings."""
    from sklearn.cluster import KMeans
    import umap
    
    kmeans = KMeans(n_clusters=optimal_k, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(df_prepared)
    
    reducer = umap.UMAP(random_state=random_state)
    embedding_umap = reducer.fit_transform(df_prepared)
    
    return labels, embedding_umap


def plot_clusters_umap(
    embedding_umap,
    labels,
    group_labels=None,
    title="Clusters in UMAP Space",
    separate_figures=False,
    save_dir=None,
    filename_prefix=None,
):
    """Plots UMAP scatterplot colored by cluster labels, optionally split by group_labels."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd
    import numpy as np
    from pathlib import Path
    import re
    
    display_labels = np.asarray(labels) + 1
    df_plot = pd.DataFrame({
        'UMAP 1': embedding_umap[:, 0],
        'UMAP 2': embedding_umap[:, 1],
        'Cluster': display_labels
    })
    
    def _ordered_groups(groups):
        preferred_order = ["Control", "Treatment"]
        ordered = [g for g in preferred_order if g in groups]
        ordered.extend([g for g in groups if g not in ordered])
        return ordered

    def _safe_name(value):
        return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_").lower()

    def _save_current_figure(group_name=None):
        if save_dir is None:
            return
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = filename_prefix or _safe_name(title)
        suffix = f"_{_safe_name(group_name)}" if group_name is not None else ""
        plt.savefig(output_dir / f"{prefix}{suffix}.png", dpi=300, bbox_inches="tight")

    if group_labels is not None:
        df_plot['Group'] = group_labels
        groups = _ordered_groups(df_plot['Group'].dropna().unique())

        if separate_figures:
            figures = {}
            for g_name in groups:
                subset = df_plot[df_plot['Group'] == g_name]
                fig, ax = plt.subplots(figsize=(7, 6))
                sns.scatterplot(
                    data=subset, x='UMAP 1', y='UMAP 2', hue='Cluster',
                    palette='viridis', s=30, alpha=0.7, ax=ax
                )
                ax.set_xlabel("UMAP 1")
                ax.set_ylabel("UMAP 2")
                plt.tight_layout()
                _save_current_figure(g_name)
                figures[g_name] = fig
                plt.show()
            return figures

        fig, axes = plt.subplots(1, len(groups), figsize=(14, 6), sharex=True, sharey=True)
        if len(groups) == 1:
            axes = [axes]
        for ax, g_name in zip(axes, groups):
            subset = df_plot[df_plot['Group'] == g_name]
            sns.scatterplot(
                data=subset, x='UMAP 1', y='UMAP 2', hue='Cluster',
                palette='viridis', s=30, alpha=0.7, ax=ax
            )
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
        plt.tight_layout()
        _save_current_figure()
        plt.show()
        return fig
    else:
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.scatterplot(
            data=df_plot, x='UMAP 1', y='UMAP 2', hue='Cluster',
            palette='viridis', s=30, alpha=0.7, ax=ax
        )
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        plt.tight_layout()
        _save_current_figure()
        plt.show()
        return fig


def generate_cluster_profile_table(df_original, labels, feature_cols):
    """Generates a profiling table for all original variables across clusters (mean for numeric, mode for categorical)."""
    import pandas as pd
    import numpy as np
    
    df_prof = df_original[feature_cols].copy()
    df_prof['cluster'] = np.asarray(labels) + 1
    
    profile_rows = []
    
    for col in feature_cols:
        series = df_prof[col]
        if pd.api.types.is_numeric_dtype(series):
            means = df_prof.groupby('cluster')[col].mean()
            row = {'Feature': col, 'Type': 'Numeric (Mean)'}
            for cl, val in means.items():
                row[f'Cluster {cl}'] = f"{val:.3f}"
            profile_rows.append(row)
        else:
            row = {'Feature': col, 'Type': 'Categorical (Mode)'}
            for cl in sorted(df_prof['cluster'].unique()):
                subset = df_prof[df_prof['cluster'] == cl][col].dropna()
                if not subset.empty:
                    mode_val = subset.mode().iloc[0]
                    pct = (subset == mode_val).mean() * 100
                    row[f'Cluster {cl}'] = f"{mode_val} ({pct:.1f}%)"
                else:
                    row[f'Cluster {cl}'] = "N/A"
            profile_rows.append(row)
            
    df_summary = pd.DataFrame(profile_rows)
    return df_summary


def plot_cluster_profile_heatmap(
    df_prepared,
    labels,
    feature_names,
    top_n=15,
    title="Cluster Profiles Heatmap",
    feature_label_map=None,
    save_dir=None,
    filename_prefix=None,
):
    """Computes cluster profiles on scaled features and plots an annotated heatmap."""
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path
    import re
    
    if not isinstance(df_prepared, pd.DataFrame):
        df_prepared = pd.DataFrame(df_prepared, columns=feature_names)
    
    df_clustered = df_prepared.copy()
    df_clustered['cluster'] = pd.Series(labels).to_numpy() + 1
    
    cluster_profiles = df_clustered.groupby('cluster').mean()
    ranked_features = cluster_profiles.std().sort_values(ascending=False).index
    if top_n is None:
        selected_features = ranked_features
    else:
        selected_features = ranked_features[:top_n]
    heatmap_data = cluster_profiles[selected_features].T
    heatmap_data = heatmap_data.rename(index=lambda col: _get_feature_label(col, feature_label_map))
    
    fig_height = max(8, min(0.35 * len(selected_features) + 2, 24))
    plt.figure(figsize=(12, fig_height))
    sns.heatmap(heatmap_data, cmap='RdYlGn', center=0, annot=True, fmt=".2f")
    plt.tight_layout()
    if save_dir is not None:
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = filename_prefix or re.sub(r"[^A-Za-z0-9_-]+", "_", title.strip()).strip("_").lower()
        plt.savefig(output_dir / f"{prefix}.png", dpi=300, bbox_inches="tight")
    plt.show()
    
    return heatmap_data


def plot_cluster_outcomes(
    df_view,
    cluster_col,
    group_col,
    target_cols,
    target_labels,
    separate_figures=False,
    save_dir=None,
    filename_prefix=None,
    ylim=None,
):
    """Plots boxplots and stripplots of target outcomes by cluster, optionally split by group_col."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path
    import re

    def _ordered_groups(groups):
        preferred_order = ["Control", "Treatment"]
        ordered = [g for g in preferred_order if g in groups]
        ordered.extend([g for g in groups if g not in ordered])
        return ordered

    def _safe_name(value):
        return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_").lower()

    def _save_current_figure(target_name, group_name=None):
        if save_dir is None:
            return
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = filename_prefix or "cluster_outcomes"
        suffix = f"_{_safe_name(target_name)}"
        suffix += f"_{_safe_name(group_name)}" if group_name is not None else ""
        plt.savefig(output_dir / f"{prefix}{suffix}.png", dpi=300, bbox_inches="tight")
    
    for col, name in zip(target_cols, target_labels):
        if col not in df_view.columns:
            continue
        
        subset = df_view.dropna(subset=[col]).copy()
        if len(subset) == 0:
            continue

        subset["Cluster"] = subset[cluster_col] + 1
        cluster_order = sorted(subset["Cluster"].unique())
        groups = _ordered_groups(subset[group_col].dropna().unique())

        if separate_figures:
            figures = {}
            for gp in groups:
                gp_subset = subset[subset[group_col] == gp]
                fig, ax = plt.subplots(figsize=(7, 6))
                sns.boxplot(
                    data=gp_subset, x="Cluster", y=col,
                    order=cluster_order,
                    color='lightgray', showfliers=False, ax=ax
                )
                sns.stripplot(
                    data=gp_subset, x="Cluster", y=col,
                    order=cluster_order,
                    palette='viridis', size=4, alpha=0.7, jitter=True,
                    ax=ax
                )
                ax.set_xlabel("Cluster")
                ax.set_ylabel(name)
                if ylim is not None:
                    ax.set_ylim(*ylim)
                elif col == 'gpa_scal010_mean_f_el':
                    ax.set_ylim(2.8, 10)
                elif col == 'absent_eoy_tot_el':
                    ax.set_ylim(0, 200)
                plt.tight_layout()
                _save_current_figure(name, gp)
                figures[gp] = fig
                plt.show()
            continue

        fig, axes = plt.subplots(1, len(groups), figsize=(14, 6), sharey=True)
        if len(groups) == 1:
            axes = [axes]
            
        for idx, gp in enumerate(groups):
            gp_subset = subset[subset[group_col] == gp]
            sns.boxplot(
                data=gp_subset, x="Cluster", y=col,
                order=cluster_order,
                color='lightgray', showfliers=False, ax=axes[idx]
            )
            sns.stripplot(
                data=gp_subset, x="Cluster", y=col,
                order=cluster_order,
                palette='viridis', size=4, alpha=0.7, jitter=True, ax=axes[idx]
            )
            axes[idx].set_xlabel("Cluster")
            if idx == 0:
                axes[idx].set_ylabel(name)
            else:
                axes[idx].set_ylabel("")
            if ylim is not None:
                axes[idx].set_ylim(*ylim)
            elif col == 'gpa_scal010_mean_f_el':
                axes[idx].set_ylim(2.8, 10)
            elif col == 'absent_eoy_tot_el':
                axes[idx].set_ylim(0, 200)
        plt.tight_layout()
        _save_current_figure(name)
        plt.show()


def compare_cluster_treatment_outcomes(df_view, cluster_col, group_col, target_cols, target_labels):
    """Compare Treatment vs Control within each cluster using Welch and Mann-Whitney tests."""
    import pandas as pd
    import numpy as np
    from scipy.stats import mannwhitneyu, ttest_ind
    from IPython.display import display, Markdown
    
    clusters = sorted(df_view[cluster_col].unique())
    results_list = []
    
    for col, name in zip(target_cols, target_labels):
        if col not in df_view.columns:
            continue
            
        display(Markdown(f"### --- Treatment vs Control Comparison for **{name}** by Cluster ---"))
        
        for c in clusters:
            cluster_data = df_view[df_view[cluster_col] == c]
            
            treatment_vals = cluster_data[cluster_data[group_col] == "Treatment"][col].dropna()
            control_vals = cluster_data[cluster_data[group_col] == "Control"][col].dropna()
            
            n_t, n_c = len(treatment_vals), len(control_vals)
            med_t = np.median(treatment_vals) if n_t > 0 else np.nan
            med_c = np.median(control_vals) if n_c > 0 else np.nan
            mean_t = np.mean(treatment_vals) if n_t > 0 else np.nan
            mean_c = np.mean(control_vals) if n_c > 0 else np.nan
            
            welch_stat, welch_p = np.nan, np.nan
            mw_stat, mw_p = np.nan, np.nan
            welch_sig = "N/A"
            mw_sig = "N/A"
            direction = "No diff"
            
            if n_t > 2 and n_c > 2:
                welch_stat, welch_p = ttest_ind(
                    treatment_vals, control_vals, equal_var=False, nan_policy="omit"
                )
                mw_stat, mw_p = mannwhitneyu(
                    treatment_vals, control_vals, alternative="two-sided"
                )
                welch_sig = "Significant" if welch_p < 0.05 else "Not Significant"
                mw_sig = "Significant" if mw_p < 0.05 else "Not Significant"
                if welch_p < 0.05 or mw_p < 0.05:
                    if name in ["GPA", "Teacher Perception Change"]:
                        direction = "Positive" if mean_t > mean_c else "Negative"
                    else:  # Absenteeism
                        direction = "Positive" if mean_t < mean_c else "Negative"
                    
            cluster_label = c + 1
            print(f"Cluster {cluster_label}:")
            print(f"  - Control:   N={n_c}, Mean={mean_c:.3f} (Med={med_c:.3f})")
            print(f"  - Treatment: N={n_t}, Mean={mean_t:.3f} (Med={med_t:.3f})")
            if not np.isnan(welch_p) and not np.isnan(mw_p):
                print(f"  - Welch's t-test p-value: {welch_p:.4e} ({welch_sig})")
                print(f"  - Mann-Whitney U test p-value: {mw_p:.4e} ({mw_sig})")
                if welch_sig == "Significant" or mw_sig == "Significant":
                    print(f"  - Outcome direction: **{direction} difference**.")
                else:
                    print("  - Outcome direction: No statistically significant difference.")
            else:
                print("  - Not enough data to compute tests.")
            print("-" * 30)
            
            results_list.append({
                'Outcome': name,
                'Cluster': cluster_label,
                'Control N': n_c,
                'Control Mean': mean_c,
                'Treatment N': n_t,
                'Treatment Mean': mean_t,
                'Welch p-value': welch_p,
                'Welch Significance': welch_sig,
                'Mann-Whitney p-value': mw_p,
                'Mann-Whitney Significance': mw_sig,
                'Impact': direction
            })
            
    df_results = pd.DataFrame(results_list)
    return df_results


