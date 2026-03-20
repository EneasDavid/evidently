from __future__ import annotations

import math
import re
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from evidently import Dataset
from evidently import Report
from evidently.presets import DataSummaryPreset
from shapely.geometry import Point
from shapely.geometry import box

# Define um CRS metrico unico para todas as distancias e comprimentos.
METRIC_CRS = "EPSG:3857"


def build_result(
    iso_id: str,
    iso_name: str,
    capability_level: str,
    qualification_status: str,
    strict_iso_fit: str,
    assessment_mode: str,
    status: str,
    primary_metric_name: str,
    primary_value: float,
    threshold: str,
    issue_count: int,
    evaluation_scope: str,
    requires_external_reference: str,
    library_stack: str,
    evidence: str,
    limitation: str,
) -> dict[str, Any]:
    # Retorna um dicionario padrao para todas as funcoes ISO.
    return {
        # Guarda o identificador curto da dimensao ISO.
        "iso_id": iso_id,
        # Guarda o nome completo da dimensao ISO.
        "iso_name": iso_name,
        # Resume se a dimensao ficou qualificada ou desqualificada.
        "capability_level": capability_level,
        # Registra a decisao rigorosa de qualificacao.
        "qualification_status": qualification_status,
        # Registra se a aderencia exata a ISO foi confirmada.
        "strict_iso_fit": strict_iso_fit,
        # Explica o modo de avaliacao adotado.
        "assessment_mode": assessment_mode,
        # Resume o estado final da verificacao do dataset.
        "status": status,
        # Registra qual foi a metrica principal usada no resumo.
        "primary_metric_name": primary_metric_name,
        # Registra o valor numerico principal da avaliacao.
        "primary_value": primary_value,
        # Registra o limite de comparacao ou criterio de leitura.
        "threshold": threshold,
        # Conta quantos problemas ou alertas foram encontrados.
        "issue_count": issue_count,
        # Explica o escopo exato do que foi avaliado.
        "evaluation_scope": evaluation_scope,
        # Informa se essa dimensao depende de fonte de referencia externa.
        "requires_external_reference": requires_external_reference,
        # Lista as bibliotecas usadas para implementar a avaliacao.
        "library_stack": library_stack,
        # Guarda a evidencia textual principal para leitura humana.
        "evidence": evidence,
        # Guarda a principal limitacao metodologica da verificacao.
        "limitation": limitation,
    }


############################################################
# ISO 1 - Completude
############################################################
def iso_1_completude(
    rail_gdf: gpd.GeoDataFrame,
    stations_gdf: gpd.GeoDataFrame,
    cell_size_m: float = 10_000.0,
    min_rail_km: float = 2.0,
) -> dict[str, Any]:
    # ISO 1 - Completude
    # Projeta a camada de ferrovias para um CRS metrico.
    rail_metric = rail_gdf.to_crs(METRIC_CRS)
    # Projeta a camada de estacoes para o mesmo CRS metrico.
    stations_metric = stations_gdf.to_crs(METRIC_CRS)
    # Extrai os limites minimos e maximos da camada ferroviaria.
    minx, miny, maxx, maxy = rail_metric.total_bounds
    # Gera a sequencia de coordenadas X que define a grade regular.
    x_values = np.arange(minx, maxx + cell_size_m, cell_size_m)
    # Gera a sequencia de coordenadas Y que define a grade regular.
    y_values = np.arange(miny, maxy + cell_size_m, cell_size_m)
    # Cria uma lista vazia para acumular as celulas candidatas.
    grid_rows: list[dict[str, Any]] = []

    # Percorre cada faixa X da grade.
    for x_start in x_values[:-1]:
        # Percorre cada faixa Y da grade.
        for y_start in y_values[:-1]:
            # Monta a celula quadrada corrente da grade.
            cell = box(x_start, y_start, x_start + cell_size_m, y_start + cell_size_m)
            # Calcula o comprimento total de ferrovia contido nessa celula.
            rail_length_km = rail_metric.clip(cell).length.sum() / 1000.0
            # Conta quantas estacoes tocam ou caem dentro da celula.
            station_count = int(stations_metric.intersects(cell).sum())
            # Calcula o centroide da celula ainda no CRS metrico.
            centroid_metric = cell.centroid
            # Converte o centroide da celula para o CRS geografico original da base.
            centroid_geo = gpd.GeoSeries([centroid_metric], crs=METRIC_CRS).to_crs(rail_gdf.crs).iloc[0]
            # Empilha todas as medidas da celula para analise posterior.
            grid_rows.append(
                {
                    "rail_length_km": rail_length_km,
                    "station_count": station_count,
                    "centroid_lon": centroid_geo.x,
                    "centroid_lat": centroid_geo.y,
                }
            )

    # Converte as celulas medidas em um DataFrame para facilitar filtros.
    grid_df = pd.DataFrame(grid_rows)
    # Mantem apenas as celulas que realmente tem extensao ferroviaria relevante.
    eligible_cells = grid_df[grid_df["rail_length_km"] >= min_rail_km].copy()
    # Separa as celulas com ferrovia relevante mas sem nenhuma estacao registrada.
    gap_cells = eligible_cells[eligible_cells["station_count"] == 0].copy()
    # Calcula a proporcao de possiveis lacunas entre as celulas elegiveis.
    gap_share = float(len(gap_cells) / len(eligible_cells)) if len(eligible_cells) else 0.0
    # Ordena os casos mais fortes de possivel omissao pela maior extensao ferroviaria sem estacao.
    top_gap_cells = gap_cells.sort_values("rail_length_km", ascending=False).head(3)
    # Resume os principais exemplos em uma string curta para o terminal.
    sample_text = "; ".join(
        [
            f"lon={row.centroid_lon:.5f}, lat={row.centroid_lat:.5f}, rail_km={row.rail_length_km:.3f}"
            for row in top_gap_cells.itertuples()
        ]
    )
    # Define o status final da avaliacao com base na existencia de lacunas candidatas.
    status = "ALERTA" if len(gap_cells) else "PASSA"
    # Explica a principal evidencia encontrada na analise.
    evidence = (
        f"{len(gap_cells)} celulas sem estacao em {len(eligible_cells)} celulas elegiveis "
        f"({gap_share:.2%}) com grade de {int(cell_size_m)} m e minimo de {min_rail_km:.1f} km. "
        f"Exemplos: {sample_text or 'nenhum exemplo encontrado'}."
    )
    # Documenta a principal limitacao deste check de completude.
    limitation = (
        "Check por proxy espacial: detecta regioes com cobertura potencialmente incompleta, "
        "mas nao substitui comparacao com ortofoto ou outra fonte externa de referencia."
    )
    # Monta o resultado padrao da ISO 1.
    return build_result(
        iso_id="ISO 1",
        iso_name="Completude",
        capability_level="DESQUALIFICADA",
        qualification_status="DESQUALIFICADA",
        strict_iso_fit="NAO",
        assessment_mode="proxy_heuristico_por_densidade",
        status=status,
        primary_metric_name="gap_share",
        primary_value=gap_share,
        threshold="quanto mais proximo de 0, melhor",
        issue_count=int(len(gap_cells)),
        evaluation_scope="sinal heuristico de cobertura espacial com grade regular; nao confirma omissao real de feicoes",
        requires_external_reference="SIM",
        library_stack="geopandas|shapely|numpy|pandas|evidently",
        evidence=evidence,
        limitation=limitation,
    )


############################################################
# ISO 2 - Consistencia logica
############################################################
def iso_2_consistencia_logica(
    rail_gdf: gpd.GeoDataFrame,
    stations_gdf: gpd.GeoDataFrame,
    endpoint_tolerance_m: float = 50.0,
    station_snap_tolerance_m: float = 25.0,
) -> dict[str, Any]:
    # ISO 2 - Consistencia logica
    # Projeta as ferrovias para um CRS metrico.
    rail_metric = rail_gdf.to_crs(METRIC_CRS)
    # Projeta as estacoes para o mesmo CRS metrico.
    stations_metric = stations_gdf.to_crs(METRIC_CRS)
    # Conta geometrias invalidas no layer de ferrovias.
    invalid_rail_count = int((~rail_metric.geometry.is_valid).sum())
    # Conta geometrias invalidas no layer de estacoes.
    invalid_station_count = int((~stations_metric.geometry.is_valid).sum())
    # Cria uma lista vazia para armazenar os extremos das linhas.
    endpoints: list[tuple[int, Point]] = []

    # Percorre cada geometria de ferrovia.
    for feature_index, geometry in rail_metric.geometry.items():
        # Extrai a primeira e a ultima coordenada da linha.
        coords = list(geometry.coords)
        # Registra o ponto inicial da linha.
        endpoints.append((feature_index, Point(coords[0])))
        # Registra o ponto final da linha.
        endpoints.append((feature_index, Point(coords[-1])))

    # Cria um dicionario de adjacencia para modelar conectividade entre trechos.
    adjacency: dict[int, set[int]] = {feature_index: set() for feature_index in rail_metric.index}

    # Percorre os extremos por indice para comparar cada par uma unica vez.
    for left_index, (feature_left, point_left) in enumerate(endpoints):
        # Percorre os demais extremos ainda nao comparados.
        for feature_right, point_right in endpoints[left_index + 1 :]:
            # Ignora comparacao do trecho com ele mesmo.
            if feature_left == feature_right:
                continue
            # Conecta os trechos quando seus extremos estao dentro da tolerancia.
            if point_left.distance(point_right) <= endpoint_tolerance_m:
                adjacency[feature_left].add(feature_right)
                adjacency[feature_right].add(feature_left)

    # Cria uma estrutura para marcar os trechos ja visitados.
    visited: set[int] = set()
    # Cria uma lista para acumular os componentes conectados da rede.
    components: list[list[int]] = []

    # Percorre cada trecho presente no grafo de adjacencia.
    for node in adjacency:
        # Pula o trecho caso ele ja tenha sido explorado antes.
        if node in visited:
            continue
        # Inicializa a pilha de busca com o trecho atual.
        stack = [node]
        # Inicializa o componente conectado corrente.
        component: list[int] = []

        # Executa uma busca em profundidade para reunir todo o componente.
        while stack:
            # Remove o ultimo elemento da pilha.
            current_node = stack.pop()
            # Evita reprocessar o mesmo trecho.
            if current_node in visited:
                continue
            # Marca o trecho atual como visitado.
            visited.add(current_node)
            # Adiciona o trecho ao componente corrente.
            component.append(current_node)
            # Empilha os vizinhos ainda nao vistos.
            stack.extend(adjacency[current_node] - visited)

        # Armazena o componente encontrado.
        components.append(component)

    # Inicializa um contador para pares de linhas que se sobrepoem.
    overlap_pairs = 0

    # Percorre cada par de geometrias de ferrovia.
    for left_index, left_geometry in rail_metric.geometry.items():
        # Percorre apenas os pares seguintes para evitar dupla contagem.
        for right_index, right_geometry in rail_metric.geometry.items():
            # Interrompe a metade inferior da matriz de comparacao.
            if right_index <= left_index:
                continue
            # Calcula a interseccao entre os dois trechos.
            intersection = left_geometry.intersection(right_geometry)
            # Conta como sobreposicao apenas quando a interseccao tem comprimento relevante.
            if intersection.length > 0.1:
                overlap_pairs += 1

    # Calcula a distancia minima de cada estacao para a rede ferroviaria.
    nearest_rail_distance_m = stations_metric.geometry.apply(lambda point: rail_metric.distance(point).min())
    # Filtra as estacoes que ficaram fora do corredor esperado pela tolerancia dada.
    off_corridor_stations = stations_gdf.loc[nearest_rail_distance_m > station_snap_tolerance_m, ["nome", "municipio"]].copy()
    # Copia as distancias das estacoes problematizadas para o mesmo DataFrame.
    off_corridor_stations["distance_m"] = nearest_rail_distance_m[nearest_rail_distance_m > station_snap_tolerance_m].round(3).values
    # Separa os nomes dos trechos que ficaram fora do maior componente conectado.
    isolated_component_names = []

    # Ordena os componentes do menor para o maior para destacar os isolados.
    for component in sorted(components, key=len):
        # Registra apenas componentes menores que o maior bloco da rede.
        if len(component) < max(len(item) for item in components):
            isolated_component_names.extend(rail_gdf.loc[component, "nome"].astype(str).tolist())

    # Soma um total simples de achados logicos para o resumo.
    total_issues = invalid_rail_count + invalid_station_count + overlap_pairs + max(len(components) - 1, 0) + len(off_corridor_stations)
    # Define o status final com base no total de problemas encontrados.
    status = "ALERTA" if total_issues else "PASSA"
    # Resume os principais sinais encontrados para leitura rapida.
    evidence = (
        f"invalid_rail={invalid_rail_count}, invalid_station={invalid_station_count}, "
        f"overlap_pairs={overlap_pairs}, connected_components={len(components)}, "
        f"stations_off_corridor>{station_snap_tolerance_m:.0f}m={len(off_corridor_stations)}. "
        f"Componentes isolados: {', '.join(isolated_component_names[:3]) or 'nenhum'}. "
        f"Exemplos off-corridor: "
        f"{off_corridor_stations.head(3).to_dict('records') if len(off_corridor_stations) else 'nenhum'}."
    )
    # Explica a principal limitacao desta verificacao.
    limitation = (
        "A topologia foi avaliada por conectividade de extremos, sobreposicao linear e proximidade "
        "estacao-ferrovia; regras mais completas exigiriam modelo de rede ou topologia dedicada."
    )
    # Monta o resultado padrao da ISO 2.
    return build_result(
        iso_id="ISO 2",
        iso_name="Consistencia logica",
        capability_level="QUALIFICADA_PARCIAL",
        qualification_status="QUALIFICADA_PARCIAL",
        strict_iso_fit="SIM_COM_ESCOPO",
        assessment_mode="regras_topologicas_de_rede_linear",
        status=status,
        primary_metric_name="logical_issue_count",
        primary_value=float(total_issues),
        threshold="0 problemas logicos",
        issue_count=int(total_issues),
        evaluation_scope="consistencia topologica e conectividade de pontos/linhas da rede ferroviaria; nao cobre sliver polygon porque a base nao tem poligonos",
        requires_external_reference="NAO",
        library_stack="geopandas|shapely|pandas|evidently",
        evidence=evidence,
        limitation=limitation,
    )


############################################################
# ISO 3 - Precisao posicional
############################################################
def iso_3_precisao_posicional(
    rail_gdf: gpd.GeoDataFrame,
    stations_gdf: gpd.GeoDataFrame,
    station_snap_tolerance_m: float = 25.0,
) -> dict[str, Any]:
    # ISO 3 - Precisao posicional
    # Confere se a base de estacoes traz colunas de latitude e longitude para comparacao interna.
    has_latlon_columns = {"Latitude", "Longitude"}.issubset(stations_gdf.columns)

    # Se as colunas nao existirem, a verificacao fica inviavel com a base atual.
    if not has_latlon_columns:
        # Retorna imediatamente um resultado nao avaliavel.
        return build_result(
            iso_id="ISO 3",
            iso_name="Precisao posicional",
            capability_level="DESQUALIFICADA",
            qualification_status="DESQUALIFICADA",
            strict_iso_fit="NAO",
            assessment_mode="sem_referencia_interna",
            status="NAO_AVALIAVEL",
            primary_metric_name="rmse_m",
            primary_value=float("nan"),
            threshold="necessita referencia espacial",
            issue_count=0,
            evaluation_scope="nao avaliado por ausencia de referencia coordenada",
            requires_external_reference="SIM",
            library_stack="geopandas|shapely|pandas|evidently",
            evidence="A camada de estacoes nao possui Latitude/Longitude para comparacao interna.",
            limitation="Sem coluna de referencia ou fonte externa, nao ha como medir deslocamento.",
        )

    # Converte o campo de longitude para numerico por seguranca.
    longitude_series = pd.to_numeric(stations_gdf["Longitude"], errors="coerce")
    # Converte o campo de latitude para numerico por seguranca.
    latitude_series = pd.to_numeric(stations_gdf["Latitude"], errors="coerce")
    # Cria pontos de referencia a partir dos campos tabulares Latitude/Longitude.
    reference_points = gpd.GeoSeries(
        [Point(lon, lat) for lon, lat in zip(longitude_series, latitude_series)],
        crs=stations_gdf.crs,
    )
    # Calcula a distancia entre a geometria oficial da estacao e o ponto reconstruido pelos atributos.
    internal_delta_m = stations_gdf.to_crs(METRIC_CRS).distance(reference_points.to_crs(METRIC_CRS))
    # Calcula o RMSE interno entre geometrias e atributos de coordenadas.
    internal_rmse_m = math.sqrt(float((internal_delta_m.pow(2)).mean()))
    # Reprojeta estacoes para o CRS metrico.
    stations_metric = stations_gdf.to_crs(METRIC_CRS)
    # Reprojeta ferrovias para o mesmo CRS metrico.
    rail_metric = rail_gdf.to_crs(METRIC_CRS)
    # Calcula a menor distancia de cada estacao ate qualquer trecho ferroviario.
    nearest_rail_distance_m = stations_metric.geometry.apply(lambda point: rail_metric.distance(point).min())
    # Calcula o RMSE das estacoes em relacao ao corredor ferroviario.
    corridor_rmse_m = math.sqrt(float((nearest_rail_distance_m.pow(2)).mean()))
    # Filtra as estacoes cuja distancia ao corredor superou a tolerancia assumida.
    positional_outliers = stations_gdf.loc[nearest_rail_distance_m > station_snap_tolerance_m, ["nome", "municipio"]].copy()
    # Replica o valor da distancia para os registros discrepantes.
    positional_outliers["distance_m"] = nearest_rail_distance_m[nearest_rail_distance_m > station_snap_tolerance_m].round(3).values
    # Define o status final da verificacao.
    status = "ALERTA" if len(positional_outliers) else "PASSA"
    # Resume a evidencia principal em um texto legivel.
    evidence = (
        f"rmse_geometry_vs_latlon={internal_rmse_m:.3f} m, "
        f"max_geometry_vs_latlon={internal_delta_m.max():.3f} m, "
        f"rmse_station_to_rail={corridor_rmse_m:.3f} m, "
        f"outliers_station_to_rail>{station_snap_tolerance_m:.0f}m={len(positional_outliers)}. "
        f"Exemplos: {positional_outliers.head(3).to_dict('records') if len(positional_outliers) else 'nenhum'}."
    )
    # Registra a limitacao principal desta avaliacao.
    limitation = (
        "A base nao traz ground truth externo; por isso a precisao foi demonstrada por referencia interna "
        "Latitude/Longitude e por alinhamento da estacao com a malha ferroviaria."
    )
    # Monta o resultado padrao da ISO 3.
    return build_result(
        iso_id="ISO 3",
        iso_name="Precisao posicional",
        capability_level="DESQUALIFICADA",
        qualification_status="DESQUALIFICADA",
        strict_iso_fit="NAO",
        assessment_mode="rmse_interno_e_alinhamento_ao_corredor",
        status=status,
        primary_metric_name="internal_rmse_m",
        primary_value=float(internal_rmse_m),
        threshold=f"RMSE baixo e 0 outliers acima de {station_snap_tolerance_m:.0f} m",
        issue_count=int(len(positional_outliers)),
        evaluation_scope="consistencia interna de coordenadas e plausibilidade da estacao perto da ferrovia; nao mede acuracia absoluta contra ground truth",
        requires_external_reference="SIM",
        library_stack="geopandas|shapely|math|pandas|evidently",
        evidence=evidence,
        limitation=limitation,
    )


############################################################
# ISO 4 - Qualidade tematica
############################################################
def iso_4_qualidade_tematica(
    rail_gdf: gpd.GeoDataFrame,
    stations_gdf: gpd.GeoDataFrame,
) -> dict[str, Any]:
    # ISO 4 - Qualidade tematica
    # Seleciona trechos com concessionaria preenchida mas administracao nao marcada como concessionada.
    rail_concession_conflicts = rail_gdf[
        rail_gdf["concession"].notna() & (rail_gdf["administra"].astype(str) != "Concessionada")
    ].copy()
    # Seleciona trechos ativos cuja situacao fisica nao aparece como construida.
    rail_active_status_conflicts = rail_gdf[
        (rail_gdf["operaciona"].astype(str) == "Sim") & (rail_gdf["situacaofi"].astype(str) != "Construida") & (rail_gdf["situacaofi"].astype(str) != "Construída")
    ].copy()
    # Seleciona estacoes ativas cuja situacao fisica nao aparece como construida.
    station_active_status_conflicts = stations_gdf[
        (stations_gdf["operaciona"].astype(str) == "Sim")
        & (stations_gdf["situacaofi"].astype(str) != "Construida")
        & (stations_gdf["situacaofi"].astype(str) != "Construída")
    ].copy()
    # Seleciona estacoes ativas cujo tipo de edificio ficou como desconhecido.
    station_unknown_type = stations_gdf[
        (stations_gdf["operaciona"].astype(str) == "Sim") & (stations_gdf["tipoedifme"].fillna("").astype(str) == "(1:Desconhecido)")
    ].copy()
    # Soma as violacoes fortes de regra semantica.
    hard_rule_violations = len(rail_concession_conflicts) + len(rail_active_status_conflicts) + len(station_active_status_conflicts)
    # Soma as lacunas semanticas mais brandas, como classificacao ativa desconhecida.
    soft_rule_warnings = len(station_unknown_type)
    # Soma todos os alertas tematicos para o resumo.
    total_issues = hard_rule_violations + soft_rule_warnings
    # Define o status final com base no total encontrado.
    status = "ALERTA" if total_issues else "PASSA"
    # Resume as evidencias de forma objetiva.
    evidence = (
        f"hard_rule_violations={hard_rule_violations}, soft_rule_warnings={soft_rule_warnings}. "
        f"Trechos com concessionaria mas administracao inconsistente={len(rail_concession_conflicts)}. "
        f"Estacoes ativas com tipoedifme desconhecido={len(station_unknown_type)}. "
        f"Exemplos: {rail_concession_conflicts[['nome', 'administra', 'concession']].head(3).to_dict('records') if len(rail_concession_conflicts) else 'nenhum'}."
    )
    # Explica a limitacao principal desta verificacao.
    limitation = (
        "A qualidade tematica depende de regras de dominio; o projeto demonstra que a validacao e possivel, "
        "mas o catalogo de regras deve crescer conforme o caso de uso."
    )
    # Monta o resultado padrao da ISO 4.
    return build_result(
        iso_id="ISO 4",
        iso_name="Qualidade tematica",
        capability_level="DESQUALIFICADA",
        qualification_status="DESQUALIFICADA",
        strict_iso_fit="NAO",
        assessment_mode="regras_semanticas_de_dominio",
        status=status,
        primary_metric_name="thematic_issue_count",
        primary_value=float(total_issues),
        threshold="0 inconsistencias tematicas",
        issue_count=int(total_issues),
        evaluation_scope="consistencia semantica interna de atributos; nao comprova corretude de classificacao frente a verdade de referencia",
        requires_external_reference="SIM",
        library_stack="geopandas|pandas|evidently",
        evidence=evidence,
        limitation=limitation,
    )


############################################################
# ISO 5 - Qualidade temporal
############################################################
def iso_5_qualidade_temporal(
    rail_gdf: gpd.GeoDataFrame,
    stations_gdf: gpd.GeoDataFrame,
    dataset_dir: Path,
) -> dict[str, Any]:
    # ISO 5 - Qualidade temporal
    # Junta todos os nomes de colunas das duas camadas em uma lista unica.
    all_columns = list(rail_gdf.columns) + list(stations_gdf.columns)
    # Procura colunas que parecem conter data, tempo, ano, vigencia ou atualizacao.
    temporal_columns = sorted(
        {
            column_name
            for column_name in all_columns
            if re.search(r"(data|date|time|timestamp|ano|vigenc|atual|inicio|fim)", column_name, re.IGNORECASE)
        }
    )
    # Tenta inferir um ano de referencia a partir do nome da pasta do dataset.
    year_match = re.search(r"(19|20)\d{2}", dataset_dir.name)
    # Converte o ano inferido em inteiro quando ele existir.
    dataset_year = int(year_match.group(0)) if year_match else None
    # Captura a data da auditoria para registro explicito.
    audit_date = date.today()
    # Inicializa a idade da base como ausente.
    dataset_age_years = None

    # Calcula a idade aproximada da base quando um ano foi encontrado.
    if dataset_year is not None:
        dataset_age_years = round((audit_date - date(dataset_year, 1, 1)).days / 365.25, 2)

    # Define que, sem colunas temporais e sem referencia externa, a qualidade temporal nao fica comprovada.
    status = "NAO_AVALIAVEL"
    # Resume a evidencia temporal disponivel.
    evidence = (
        f"temporal_columns={temporal_columns or 'nenhuma'}, "
        f"dataset_year_inferred={dataset_year}, "
        f"audit_date={audit_date.isoformat()}, "
        f"dataset_age_years={dataset_age_years}."
    )
    # Explica por que a quinta dimensao nao pode ser demonstrada completamente aqui.
    limitation = (
        "A base nao traz coluna temporal por feicao nem snapshot de referencia atualizado; "
        "logo nao e possivel provar atualidade, vigencia ou consistencia temporal com rigor ISO."
    )
    # Monta o resultado padrao da ISO 5.
    return build_result(
        iso_id="ISO 5",
        iso_name="Qualidade temporal",
        capability_level="DESQUALIFICADA",
        qualification_status="DESQUALIFICADA",
        strict_iso_fit="NAO",
        assessment_mode="checagem_de_metadado_minimo",
        status=status,
        primary_metric_name="temporal_column_count",
        primary_value=float(len(temporal_columns)),
        threshold="> 0 colunas temporais e/ou fonte externa temporal",
        issue_count=0,
        evaluation_scope="apenas presenca ou ausencia de campos temporais e idade inferida do dataset",
        requires_external_reference="SIM",
        library_stack="re|datetime|pandas|evidently",
        evidence=evidence,
        limitation=limitation,
    )


def load_layers(dataset_dir: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    # Monta o caminho do shapefile de ferrovias dentro da pasta do dataset.
    rail_path = dataset_dir / "Ferrovias_IBGE 2022_AL.shp"
    # Monta o caminho do shapefile de estacoes dentro da pasta do dataset.
    station_path = dataset_dir / "Estacoes ferroviarias.shp"
    # Le a camada de ferrovias com geopandas.
    rail_gdf = gpd.read_file(rail_path)
    # Le a camada de estacoes com geopandas.
    station_gdf = gpd.read_file(station_path)
    # Retorna as duas camadas para o restante do fluxo.
    return rail_gdf, station_gdf


def save_evidently_report(dataframe: pd.DataFrame, html_path: Path) -> None:
    # Cria uma copia do DataFrame para nao alterar o original.
    clean_df = dataframe.copy()

    # Percorre cada coluna para preparar tipos mais amigaveis ao Evidently.
    for column_name in clean_df.columns:
        # Substitui valores ausentes por None nas colunas textuais para evitar conflitos com pd.NA.
        if pd.api.types.is_object_dtype(clean_df[column_name]) or pd.api.types.is_string_dtype(clean_df[column_name]):
            clean_df[column_name] = clean_df[column_name].where(clean_df[column_name].notna(), None)
            clean_df[column_name] = clean_df[column_name].astype(object)

    # Construi um Dataset Evidently a partir do DataFrame ja limpo.
    dataset = Dataset.from_pandas(clean_df)
    # Cria um Report simples de sumario de dados.
    report = Report([DataSummaryPreset()], metadata={"report_name": html_path.stem})
    # Executa o report sem dataset de referencia.
    snapshot = report.run(dataset, None, name=html_path.stem)
    # Salva o report no formato HTML.
    snapshot.save_html(str(html_path))


def print_terminal_summary(results_df: pd.DataFrame, generated_files: list[Path], rail_gdf: gpd.GeoDataFrame, station_gdf: gpd.GeoDataFrame) -> None:
    # Imprime um cabecalho claro para a secao de funcoes implementadas.
    print("FUNCOES_IMPLEMENTADAS")
    # Mostra a assinatura simples da funcao de completude.
    print("- iso_1_completude(rail_gdf, stations_gdf, cell_size_m=10000.0, min_rail_km=2.0)")
    # Mostra a assinatura simples da funcao de consistencia logica.
    print("- iso_2_consistencia_logica(rail_gdf, stations_gdf, endpoint_tolerance_m=50.0, station_snap_tolerance_m=25.0)")
    # Mostra a assinatura simples da funcao de precisao posicional.
    print("- iso_3_precisao_posicional(rail_gdf, stations_gdf, station_snap_tolerance_m=25.0)")
    # Mostra a assinatura simples da funcao de qualidade tematica.
    print("- iso_4_qualidade_tematica(rail_gdf, stations_gdf)")
    # Mostra a assinatura simples da funcao de qualidade temporal.
    print("- iso_5_qualidade_temporal(rail_gdf, stations_gdf, dataset_dir)")
    # Pula uma linha para separar melhor as secoes.
    print()
    # Imprime um cabecalho para o resumo da base de entrada.
    print("RESUMO_BASE")
    # Mostra a quantidade de linhas da camada ferroviaria.
    print(f"- ferrovias_linhas={len(rail_gdf)}")
    # Mostra a quantidade de linhas da camada de estacoes.
    print(f"- estacoes_pontos={len(station_gdf)}")
    # Mostra o CRS da camada ferroviaria.
    print(f"- crs_ferrovias={rail_gdf.crs}")
    # Mostra o CRS da camada de estacoes.
    print(f"- crs_estacoes={station_gdf.crs}")
    # Pula uma linha para separar melhor as secoes.
    print()
    # Imprime um cabecalho para a tabela consolidada ISO.
    print("RESULTADOS_ISO_19157")
    # Seleciona apenas as colunas mais uteis para exibicao resumida.
    printable_df = results_df[
        [
            "iso_id",
            "iso_name",
            "qualification_status",
            "strict_iso_fit",
            "capability_level",
            "status",
            "primary_metric_name",
            "primary_value",
            "issue_count",
        ]
    ].copy()
    # Arredonda os valores numericos para deixar o terminal mais legivel.
    printable_df["primary_value"] = printable_df["primary_value"].round(6)
    # Imprime a tabela consolidada sem indice.
    print(printable_df.to_string(index=False))
    # Pula uma linha para separar as secoes.
    print()
    # Imprime um cabecalho para as evidencias textuais detalhadas.
    print("DETALHES")

    # Percorre cada resultado ISO para imprimir evidencia e limitacao.
    for row in results_df.itertuples(index=False):
        # Imprime a linha de titulo da dimensao corrente.
        print(f"[{row.iso_id} - {row.iso_name}]")
        # Imprime a qualificacao rigorosa da funcao diante da ISO.
        print(f"qualification_status: {row.qualification_status}")
        # Imprime se a aderencia exata a ISO foi confirmada ou nao.
        print(f"strict_iso_fit: {row.strict_iso_fit}")
        # Imprime o escopo metodologico real da avaliacao.
        print(f"evaluation_scope: {row.evaluation_scope}")
        # Informa se a dimensao exigiria fonte externa para ser validada de forma exata.
        print(f"requires_external_reference: {row.requires_external_reference}")
        # Informa que a implementacao foi feita com bibliotecas e nao com SQL.
        print(f"library_stack: {row.library_stack}")
        # Imprime a evidencia principal da funcao.
        print(f"evidence: {row.evidence}")
        # Imprime a limitacao principal da funcao.
        print(f"limitation: {row.limitation}")
        # Pula uma linha entre dimensoes.
        print()

    # Imprime um cabecalho para a lista de arquivos gerados.
    print("ARQUIVOS_GERADOS")

    # Percorre todos os caminhos gerados durante a execucao.
    for path in generated_files:
        # Imprime cada arquivo gerado em uma linha.
        print(f"- {path}")


def main() -> None:
    # Silencia um warning numerico interno do Evidently que nao afeta o resultado final do report.
    warnings.filterwarnings("ignore", message="invalid value encountered in scalar divide", category=RuntimeWarning)
    # Define o diretorio raiz do projeto a partir do arquivo corrente.
    project_dir = Path(__file__).resolve().parent
    # Define o diretorio onde a base geoespacial foi encontrada.
    dataset_dir = project_dir / "ferrovias-e-estacoes-ibge-2022"
    # Le as duas camadas geoespaciais do dataset.
    rail_gdf, station_gdf = load_layers(dataset_dir)
    # Executa a avaliacao ISO 1 na base carregada.
    iso_1_result = iso_1_completude(rail_gdf, station_gdf)
    # Executa a avaliacao ISO 2 na base carregada.
    iso_2_result = iso_2_consistencia_logica(rail_gdf, station_gdf)
    # Executa a avaliacao ISO 3 na base carregada.
    iso_3_result = iso_3_precisao_posicional(rail_gdf, station_gdf)
    # Executa a avaliacao ISO 4 na base carregada.
    iso_4_result = iso_4_qualidade_tematica(rail_gdf, station_gdf)
    # Executa a avaliacao ISO 5 na base carregada.
    iso_5_result = iso_5_qualidade_temporal(rail_gdf, station_gdf, dataset_dir)
    # Junta todos os resultados em um unico DataFrame tabular.
    results_df = pd.DataFrame([iso_1_result, iso_2_result, iso_3_result, iso_4_result, iso_5_result])
    # Define o caminho do CSV consolidado na raiz do projeto.
    results_csv_path = project_dir / "iso_results.csv"
    # Salva o resultado consolidado em CSV.
    results_df.to_csv(results_csv_path, index=False)
    # Define o caminho do unico relatorio HTML do Evidently.
    report_html_path = project_dir / "iso_results_report.html"
    # Gera o report Evidently para o consolidado das cinco dimensoes ISO.
    save_evidently_report(results_df.copy(), report_html_path)
    # Organiza a lista final de arquivos gerados nesta execucao.
    generated_files = [results_csv_path, report_html_path]
    # Imprime o resumo final no terminal para capturar em out.txt.
    print_terminal_summary(results_df, generated_files, rail_gdf, station_gdf)


if __name__ == "__main__":
    # Executa a funcao principal quando o arquivo e chamado como script.
    main()
