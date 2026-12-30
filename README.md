# Pipeline Multimodal para Prognóstico de Lesão Medular com Inteligência Artificial

[![CI](https://github.com/roberlancarvalho/lesao-medular-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/roberlancarvalho/lesao-medular-poc/actions/workflows/ci.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21891815-blue)](https://doi.org/10.5281/zenodo.21891815)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)](LICENSE)

Prova de conceito que combina ressonância magnética e dados clínicos para estudar o apoio ao
prognóstico de recuperação motora em lesão medular traumática, com explicabilidade em cada etapa.

**Demo pública:** [lesao-medular-poc.streamlit.app](https://lesao-medular-poc.streamlit.app/)

> **Aviso:** este protótipo **não realiza diagnóstico nem prognóstico clínico real**. Os dados
> clínicos são sintéticos e as imagens são de coluna lombar degenerativa, não de lesão medular
> traumática.

![Visão geral do app](docs/screenshots/visao-geral-app.png)

*Execução com os métodos reais. A ressonância é de um participante do conjunto público
[whole-spine](https://doi.org/10.18112/openneuro.ds005616.v1.1.6) (OpenNeuro ds005616, licença CC0), e
o Isolation Forest usou outros 24 participantes como referência. Os dados clínicos são fictícios.*

## Arquitetura

Dois módulos independentes, unidos por fusão tardia em nível tabular:

```mermaid
flowchart LR
    subgraph M1["Módulo 1: visão computacional"]
        A["Ressonância (DICOM)"] --> B["ResNet50 (ImageNet)"]
        B --> C["Isolation Forest"]
        C --> D["Lógica fuzzy"]
        B --> G["Grad-CAM"]
    end
    subgraph M2["Módulo 2: predição clínica"]
        E["ASIA, UEMS/LEMS, nível, idade, tempo desde o trauma"] --> F["Random Forest e XGBoost"]
        F --> H["Probabilidade de recuperação em 1 ano"]
        F --> S["SHAP"]
    end
    C -- "escore de anomalia" --> F
    D -- "grau fuzzy" --> F
```

O risco visual depende só da imagem. O Risco Multimodal pondera o quadro clínico. Por isso, uma
imagem de baixa anomalia pode coexistir com Risco Multimodal "Alto", e o app avisa quando os dois divergem.

![Painel que compara o risco visual isolado com o Risco Multimodal](docs/screenshots/risco-multimodal-desacoplamento.png)

*Mesma imagem, com escala ASIA A e força motora zero: o risco visual é "Intermediário" e o Risco
Multimodal é "Alto".*

## O que é real e o que é simulado

| Componente | Situação |
|---|---|
| Leitura de DICOM | Real, com imagens do RSNA 2024 Lumbar Spine |
| ResNet50 e Grad-CAM | Reais com TensorFlow (Python 3.10 a 3.13); sem ele, mapa de reserva |
| Isolation Forest | Real com TensorFlow e imagens de referência locais; sem eles, escore de reserva |
| Lógica fuzzy | Regras heurísticas; a categoria é a de maior pertinência |
| Dados clínicos | **Sintéticos**, inspirados nas variáveis do EMSCI |
| Random Forest, XGBoost e SHAP | Reais, sobre os dados sintéticos |
| Validade clínica | **Nenhuma** |

Os métodos de reserva **não equivalem** aos reais. No escore de anomalia e no mapa visual, a tela
mostra um aviso com o motivo, e o relatório JSON registra o método usado (`mri_anomaly_method` e
`visual_map_method`).

## Instalação e execução

Requer Python 3.10 a 3.13 para o backend visual completo. Em Python 3.14, o app funciona com os
métodos de reserva, porque o TensorFlow fixado no projeto não é instalado nessa versão.

```bash
git clone https://github.com/roberlancarvalho/lesao-medular-poc.git
cd lesao-medular-poc
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

O app abre em `http://localhost:8501`. O caminho mais simples é usar **Upload manual** com uma
imagem PNG, JPG ou DICOM, preencher os dados clínicos e clicar em **Executar análise multimodal**.
Cada execução gera um relatório JSON em `reports/`.

### Dataset RSNA (opcional)

O dataset pode ser baixado pela aba **Configurações** do app, com credenciais do Kaggle, ou pela
linha de comando:

```bash
mkdir -p data/rsna
kaggle competitions download -c rsna-2024-lumbar-spine-degenerative-classification -p data/rsna
python -m zipfile -e data/rsna/rsna-2024-lumbar-spine-degenerative-classification.zip data/rsna
```

As credenciais salvas pelo app ficam em texto puro em `.streamlit/secrets.toml`, que está no
`.gitignore` e nunca deve ser versionado. No Streamlit Community Cloud, use `KAGGLE_USERNAME` e
`KAGGLE_KEY` no menu **Secrets**.

## Testes e avaliação

```bash
pip install pytest ruff
ruff check --select F app.py
pytest tests/ -v
python avaliacao_sintetica.py    # AUC e Brier na base sintética, validação cruzada 5x5
```

O CI executa o lint e os testes em Python 3.11 a 3.14 a cada push ou pull request na `main`.
A avaliação mede apenas o comportamento dos modelos na base sintética, sem validade clínica.

## Estrutura

```text
app.py                    aplicação Streamlit e pipeline completo
avaliacao_sintetica.py    avaliação do Módulo 2 na base sintética
tests/                    testes automatizados
docs/screenshots/         imagens deste README
requirements.txt          dependências com versões fixadas
CITATION.cff              metadados de citação
```

## Como citar

Use o botão **Cite this repository** do GitHub ou:

> CARVALHO, R. O. *lesao-medular-poc: Pipeline Multimodal para Prognóstico de Lesão Medular*.
> Software. Zenodo, 2026. DOI: [10.5281/zenodo.21891815](https://doi.org/10.5281/zenodo.21891815).

O artigo associado ainda não foi publicado.

## Autoria

**Roberlan Oliveira de Carvalho**, Programa de Pós-Graduação em Informática, Universidade Federal
do Rio de Janeiro (UFRJ) · [ORCID](https://orcid.org/0009-0008-7724-3381) ·
[roberlan.carvalho@gmail.com](mailto:roberlan.carvalho@gmail.com)

**Uso de IA generativa:** a concepção do problema e a arquitetura são do autor. O OpenAI Codex e o
Claude Code (Anthropic) apoiaram o desenvolvimento do software. O autor revisou o conteúdo e é
responsável por ele.

## Referências

- Breiman, L. (2001). Random Forests. *Machine Learning*. [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
- Chen, T.; Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*. [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. *CVPR*. [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)
- Liu, F. T.; Ting, K. M.; Zhou, Z.-H. (2008). Isolation Forest. *ICDM*. [10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)
- Lundberg, S. M.; Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*. [10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74)
- EMSCI. [European Multicenter Study about Spinal Cord Injury](https://www.emsci.org/)
- RSNA. [RSNA 2024 Lumbar Spine Degenerative Classification](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification). Kaggle, 2024.

## Licença

[MIT](LICENSE)
