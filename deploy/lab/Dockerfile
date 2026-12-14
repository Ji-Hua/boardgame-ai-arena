# The web service with the built website. Built from a commit, never from the working tree: see release.sh.
FROM node:22-bookworm-slim AS web
WORKDIR /src
COPY package.json package-lock.json ./
COPY web/package.json web/
COPY apps/web/package.json apps/web/
COPY packages/board-ui/package.json packages/board-ui/
RUN npm ci --workspace web --include-workspace-root --ignore-scripts --no-audit --no-fund
COPY web web
COPY packages/board-ui packages/board-ui
RUN npm run build --workspace web

FROM python:3.12-slim
WORKDIR /app
COPY server/requirements.txt .
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.txt
COPY server server
COPY --from=web /src/web/dist web/dist
ARG VERSION=unknown
ENV LAB_VERSION=${VERSION} LAB_HOST=0.0.0.0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
EXPOSE 8890
CMD ["python", "-m", "server"]
