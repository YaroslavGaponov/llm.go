package main

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/YaroslavGaponov/llm.go/internal/api"
	"github.com/YaroslavGaponov/llm.go/internal/config"
	"github.com/YaroslavGaponov/llm.go/internal/gguf"
	"github.com/YaroslavGaponov/llm.go/internal/inference"
	"github.com/YaroslavGaponov/llm.go/internal/logger"
	"github.com/YaroslavGaponov/llm.go/internal/server"
	"github.com/YaroslavGaponov/llm.go/internal/utils"
)

func main() {

	ctx := context.Background()

	config := config.Config{
		ModelFileName: utils.Getenv("MODEL_FILE_NAME", "model/qwen2.5-3b-instruct-q4_k_m.gguf"),
		MaxNewTokens:  utils.Getenv("MAX_NEW_TOKENS", 20),
		Port:          utils.Getenv("PORT", 7878),
	}

	model, err := gguf.Open(config.ModelFileName)
	if err != nil {
		panic(err)
	}
	defer model.Close()

	inference, err := inference.NewInference(model, config.MaxNewTokens)
	if err != nil {
		panic(err)
	}

	server, err := server.NewServer(inference)
	if err != nil {
		panic(err)
	}

	httpServer := &http.Server{
		Handler: api.Handler(server),
		Addr:    net.JoinHostPort("0.0.0.0", fmt.Sprint(config.Port)),
	}

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGTERM, syscall.SIGINT)

	go func() {
		logger.Log.Info().Msgf("👍 HTTP server is starting at port %d....", config.Port)
		if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			os.Exit(2)
		}
	}()

	<-stop

	logger.Log.Info().Msg("👎 Shutting down HTTP server")

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := httpServer.Shutdown(ctx); err != nil {
		os.Exit(2)
	}
}
