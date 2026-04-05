# 🎓 College Friendship Network Model

An interactive Streamlit app that models student social connections using graph theory.

## Features
- **Network Models**: Barabási–Albert (scale-free), Watts–Strogatz (small-world), Erdős–Rényi (random)
- **Graph Metrics**: Degree, Betweenness, Closeness, Eigenvector centrality, Clustering coefficient
- **Community Detection**: Greedy Modularity algorithm
- **Connectivity Analysis**: Inter-community edge heatmap, cross-community friendship ratios
- **Student Attributes**: Major, Year, GPA assigned to each node
- **Colour modes**: By Community / Major / Year

## Tabs
| Tab | Content |
|-----|---------|
| 🕸️ Network | Interactive spring-layout graph |
| 📈 Metrics | Degree distribution, centrality box-plots, node table |
| 🏘️ Communities | Stacked bar by major, community summary, modularity score |
| 🔗 Connectivity | Inter-community heatmap, cross-community ratio |
| 🏆 Top Students | Top-K influencers by Betweenness / Degree / Eigenvector |

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

App opens at **http://localhost:8501**
