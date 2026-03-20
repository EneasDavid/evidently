# Projeto simplificado

Tudo foi concentrado em um unico arquivo: `main.py`.

## Como executar

```bash
. .venv/bin/activate
python main.py | tee out.txt
```

## Arquivos principais

- `main.py`: carrega as duas camadas, executa as 5 funcoes ISO e gera o relatorio.
- `iso_results.csv`: resultado tabular final.
- `iso_results_report.html`: relatorio unico do Evidently.
- `out.txt`: saida real do terminal.

## Observacao

As verificacoes continuam feitas com bibliotecas Python, sem SQL:

- `geopandas`
- `shapely`
- `pandas`
- `evidently`
