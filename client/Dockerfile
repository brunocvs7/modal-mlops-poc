# Cliente de inferência: só o pacote `modal`, nenhum código do modelo.
#
#   docker build -t churn-client client/
#   docker run --rm -e MODAL_TOKEN_ID -e MODAL_TOKEN_SECRET -v "$PWD/io:/io" churn-client \
#       --release v1 --input /io/clientes.csv --output-dir /io/saida
#
# O token entra por variável de ambiente no `docker run`; nunca é gravado na imagem.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.16 /uv /usr/local/bin/uv
RUN uv pip install --system --no-cache "modal==1.6.4"

WORKDIR /app
COPY predict.py .

ENTRYPOINT ["python", "predict.py"]
