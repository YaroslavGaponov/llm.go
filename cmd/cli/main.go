package main

import (
	"flag"
	"fmt"
	"log"

	"github.com/YaroslavGaponov/llm.go/internal/gguf"
	"github.com/YaroslavGaponov/llm.go/internal/inference"
)

func main() {
	modelFileName := flag.String("model-file-name", "", "")
	modelMaxNewTokens := flag.Int("max-new-tokens", 20, "")

	flag.Parse()

	prompt := flag.Args()[0]

	model, err := gguf.Open(*modelFileName)
	if err != nil {
		panic(err)
	}
	defer model.Close()

	engine, err := inference.NewInference(model, *modelMaxNewTokens)
	if err != nil {
		log.Fatal(err)
	}

	answer, err := engine.Generate(prompt)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println(answer)
}
