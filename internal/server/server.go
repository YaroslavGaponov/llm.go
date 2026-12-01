package server

import (
	"encoding/json"
	"net/http"

	"github.com/YaroslavGaponov/llm.go/internal/api"
	"github.com/YaroslavGaponov/llm.go/internal/inference"
)

type Server struct {
	inference *inference.Inference
}

func NewServer(inference *inference.Inference) (*Server, error) {
	return &Server{inference: inference}, nil
}

// Ask Ask a question
// (POST /ask)
func (s *Server) Ask(w http.ResponseWriter, r *http.Request) {
	var request api.Question
	if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	answer, err := s.inference.Generate(request.Question)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	response := api.Answer{
		Answer: answer,
	}

	w.WriteHeader(http.StatusOK)
	if err := json.NewEncoder(w).Encode(&response); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

}

// Health Health check
// (GET /health)
func (s *Server) Health(w http.ResponseWriter, r *http.Request) {
	w.WriteHeader(http.StatusOK)
	w.Write([]byte(`{"status":"ok"}`))
}

// GetChat Get chat interface
// (GET /)
func (s *Server) GetChat(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Write([]byte(ChatHTML))
}
