"""
Unit tests for data processor and statistical engine.
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_processor import clean_ab_data
from src.stats_engine import (
    run_proportions_z_test,
    run_means_two_sample_test,
    analyze_segments,
    generate_executive_verdict
)


def test_data_processor_cleaning():
    # Synthetic messy dataframe with multiple rows
    data = {
        'group': ['con', 'con ', 'A', 'a', 'exp', 'Exp', 'B', 'b', None, 'invalid'] + ['con'] * 40 + ['exp'] * 40,
        'click': [0, 1, 0, 1, 1, 1, 1, 0, 0, 1] + [0] * 40 + [1] * 40,
        'session_time': [2.5, 3.1, 4.0, 2.8, 5.0, 6.2, 5.5, 9999.0, 3.0, 2.0] + [3.0] * 40 + [4.0] * 40,
        'device_type': ['mobile', 'MOBILE', 'desktop', 'Desktop', 'mobile', 'desktop', 'mobile', 'mobile', 'mobile', 'mobile'] + ['mobile'] * 80,
        'referral_source': ['search', 'seach', 'social', ' social', 'email', 'direct', 'ads', 'search', 'email', 'social'] + ['search'] * 80,
        'click_time': ['2024-01-01 10:00:00'] * 90
    }
    raw_df = pd.DataFrame(data)
    
    clean_df, telemetry = clean_ab_data(raw_df, outlier_method="3_sigma")
    
    # Check group normalization
    assert set(clean_df['group_clean'].unique()).issubset({'Control', 'Variant'})
    # Outlier 9999.0 should be filtered out
    assert clean_df['session_time'].max() < 100.0
    assert telemetry['outliers_removed'] >= 1
    # Check typo correction in referral_source
    assert 'Seach' not in clean_df['referral_source'].values
    assert 'Search' in clean_df['referral_source'].values


def test_proportions_difference_calculation():
    # Known values
    ctrl_clicks = pd.Series([1] * 200 + [0] * 800)  # p = 0.20, n = 1000
    var_clicks = pd.Series([1] * 300 + [0] * 700)   # p = 0.30, n = 1000
    
    res = run_proportions_z_test(ctrl_clicks, var_clicks, alpha=0.05)
    
    assert res['control_rate'] == pytest.approx(0.20, abs=1e-4)
    assert res['variant_rate'] == pytest.approx(0.30, abs=1e-4)
    assert res['relative_uplift_pct'] == pytest.approx(50.0, abs=1e-2)
    assert res['z_statistic'] > 5.0  # Strongly significant
    assert res['p_value'] < 0.0001
    assert res['is_significant'] is True
    assert res['statistical_power'] > 0.99


def test_means_difference_calculation():
    np.random.seed(42)
    ctrl_sessions = pd.Series(np.random.normal(loc=10.0, scale=2.0, size=500))
    var_sessions = pd.Series(np.random.normal(loc=12.0, scale=2.0, size=500))
    
    res = run_means_two_sample_test(ctrl_sessions, var_sessions, alpha=0.05)
    
    assert res['control_mean'] == pytest.approx(10.0, abs=0.3)
    assert res['variant_mean'] == pytest.approx(12.0, abs=0.3)
    assert res['t_statistic'] > 10.0
    assert res['p_value'] < 0.001
    assert res['is_significant'] is True


def test_executive_verdict_generation():
    # Significant positive CTR, neutral session time
    prop_res = {'is_significant': True, 'relative_uplift_pct': 143.0, 'p_value': 1e-100, 'alpha': 0.05}
    mean_res = {'is_significant': False, 'relative_uplift_pct': 0.1, 'p_value': 0.85, 'alpha': 0.05}
    
    verdict = generate_executive_verdict(prop_res, mean_res)
    assert verdict['status'] == "WINNER_VARIANT"
    assert "Roll out" in verdict['recommendation']


def test_full_dataset_integration():
    dataset_path = 'ab_test_dataset.csv'
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        clean_df, telemetry = clean_ab_data(df, outlier_method="3_sigma")
        
        assert telemetry['final_rows'] > 190000
        assert telemetry['retention_rate'] > 95.0
        
        ctrl = clean_df[clean_df['group_clean'] == 'Control']
        var = clean_df[clean_df['group_clean'] == 'Variant']
        
        prop_res = run_proportions_z_test(ctrl['click'], var['click'], alpha=0.05)
        mean_res = run_means_two_sample_test(ctrl['session_time'], var['session_time'], alpha=0.05)
        
        # Variant should win massively on CTR (~143% uplift)
        assert prop_res['is_significant'] is True
        assert prop_res['relative_uplift_pct'] > 100.0
        assert prop_res['z_statistic'] > 100.0
