# ---- Build stage ----
FROM golang:1.27 AS builder
WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -o main ./cmd/service

# ---- Runtime stage ----
FROM gcr.io/distroless/static-debian13
WORKDIR /app
COPY --from=builder /app/main .
EXPOSE 7878
CMD ["./main"]