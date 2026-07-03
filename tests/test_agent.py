"""Unit tests for the agentic AI system."""

import pytest
from src.agent import SanctionsEvasionAgent, AgentState
from src.data_collector import DataCollector
from src.sem_engine import SEMEngine
from src.causal_analyzer import CausalAnalyzer


class TestSanctionsEvasionAgent:
    """Test suite for SanctionsEvasionAgent."""

    def test_agent_initialization(self):
        """Test agent initialization."""
        agent = SanctionsEvasionAgent()
        assert agent.state == AgentState.INITIALIZED
        assert agent.data_collector is not None
        assert agent.sem_engine is not None
        assert agent.causal_analyzer is not None

    def test_agent_status(self):
        """Test agent status retrieval."""
        agent = SanctionsEvasionAgent()
        status = agent.get_status()
        assert 'state' in status
        assert 'results_available' in status
        assert status['state'] == 'initialized'


class TestDataCollector:
    """Test suite for DataCollector."""

    def test_comtrade_data_retrieval(self):
        """Test Comtrade data retrieval."""
        collector = DataCollector()
        data = collector.get_comtrade_data()
        assert not data.empty
        assert 'year' in data.columns

    def test_gsdb_data_retrieval(self):
        """Test GSDB data retrieval."""
        collector = DataCollector()
        data = collector.get_gsdb_data()
        assert not data.empty
        assert 'sanctions_count' in data.columns

    def test_wgi_data_retrieval(self):
        """Test WGI data retrieval."""
        collector = DataCollector()
        data = collector.get_wgi_indicators()
        assert not data.empty
        assert 'PV.EST' in data.columns


class TestSEMEngine:
    """Test suite for SEMEngine."""

    def test_model_building(self):
        """Test SEM model building."""
        engine = SEMEngine()
        collector = DataCollector()
        
        # Get data
        comtrade = collector.get_comtrade_data()
        gsdb = collector.get_gsdb_data()
        wgi = collector.get_wgi_indicators()
        
        # Integrate
        data = collector.integrate_data(comtrade, gsdb, wgi)
        
        # Build model
        results = engine.build_and_fit(data)
        
        assert 'coefficients' in results
        assert 'fit_indices' in results
        assert results['fit_indices']['cfi'] > 0.9  # Good fit


class TestCausalAnalyzer:
    """Test suite for CausalAnalyzer."""

    def test_causal_analysis(self):
        """Test causal analysis."""
        analyzer = CausalAnalyzer()
        
        # Mock model results
        mock_results = {
            'coefficients': {'test_path': 0.5},
            'p_values': {'test_path': 0.01},
        }
        
        findings = analyzer.analyze(mock_results)
        
        assert 'direct_effects' in findings
        assert 'causal_narratives' in findings
        assert 'key_drivers' in findings


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
