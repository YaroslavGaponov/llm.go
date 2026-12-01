package tokenizer

import (
	"bytes"
	"fmt"
	"sort"
	"strings"

	"github.com/dlclark/regexp2"
)

type Tokenizer struct {
	vocab       []string
	tokenToID   map[string]int
	merges      map[string]int
	special     map[string]int
	specialIDs  map[int]bool
	specialList []string

	byteEncoder map[byte]rune
	byteDecoder map[rune]byte

	pattern *regexp2.Regexp

	EOSID   int
	ImEndID int
}

func NewTokenizer(metadata map[string]any) (*Tokenizer, error) {
	t := &Tokenizer{
		tokenToID:   make(map[string]int),
		merges:      make(map[string]int),
		special:     make(map[string]int),
		specialIDs:  make(map[int]bool),
		byteEncoder: make(map[byte]rune),
		byteDecoder: make(map[rune]byte),
		EOSID:       -1,
		ImEndID:     -1,
	}

	rawTokens, ok := metadata["tokenizer.ggml.tokens"].([]any)
	if !ok {
		return nil, fmt.Errorf("tokenizer.ggml.tokens not found")
	}

	t.vocab = make([]string, len(rawTokens))

	for i, raw := range rawTokens {
		token, ok := raw.(string)
		if !ok {
			return nil, fmt.Errorf("invalid vocabulary token at %d", i)
		}

		t.vocab[i] = token
		t.tokenToID[token] = i

		if strings.HasPrefix(token, "<|") &&
			strings.HasSuffix(token, "|>") {
			t.special[token] = i
			t.specialIDs[i] = true
		}
	}

	rawMerges, ok := metadata["tokenizer.ggml.merges"].([]any)
	if !ok {
		return nil, fmt.Errorf("tokenizer.ggml.merges not found")
	}

	for i, raw := range rawMerges {
		merge, ok := raw.(string)
		if !ok {
			return nil, fmt.Errorf("invalid BPE merge at %d", i)
		}

		t.merges[merge] = i
	}

	t.initByteEncoder()

	// Qwen2 uses GPT-2-style byte-level BPE pre-tokenization.
	pattern := `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

	var err error
	t.pattern, err = regexp2.Compile(pattern, regexp2.None)
	if err != nil {
		return nil, err
	}

	t.ImEndID = t.lookup("<|im_end|>")
	t.EOSID = metadataInt(metadata, "tokenizer.ggml.eos_token_id", -1)

	if t.EOSID < 0 {
		t.EOSID = t.lookup("</s>")
	}

	for token := range t.special {
		t.specialList = append(t.specialList, token)
	}

	sort.Slice(t.specialList, func(i, j int) bool {
		return len(t.specialList[i]) > len(t.specialList[j])
	})

	return t, nil
}

func metadataInt(m map[string]any, key string, fallback int) int {
	v, ok := m[key]
	if !ok {
		return fallback
	}

	switch n := v.(type) {
	case uint32:
		return int(n)
	case uint64:
		return int(n)
	case int32:
		return int(n)
	case int64:
		return int(n)
	case int:
		return n
	}

	return fallback
}

func (t *Tokenizer) lookup(token string) int {
	if id, ok := t.tokenToID[token]; ok {
		return id
	}
	return -1
}

// GPT-2 byte-to-unicode mapping.
func (t *Tokenizer) initByteEncoder() {
	var visible []int

	for b := 33; b <= 126; b++ {
		visible = append(visible, b)
	}
	for b := 161; b <= 172; b++ {
		visible = append(visible, b)
	}
	for b := 174; b <= 255; b++ {
		visible = append(visible, b)
	}

	visibleSet := make(map[int]bool)
	for _, b := range visible {
		visibleSet[b] = true
	}

	n := 0
	for b := 0; b < 256; b++ {
		var r rune

		if visibleSet[b] {
			r = rune(b)
		} else {
			r = rune(256 + n)
			n++
		}

		t.byteEncoder[byte(b)] = r
		t.byteDecoder[r] = byte(b)
	}
}

func (t *Tokenizer) encodeBytes(data []byte) string {
	var b strings.Builder

	for _, v := range data {
		b.WriteRune(t.byteEncoder[v])
	}

	return b.String()
}

func (t *Tokenizer) encodePlain(text string) ([]int, error) {
	var result []int

	if text == "" {
		return result, nil
	}

	match, err := t.pattern.FindStringMatch(text)
	if err != nil {
		return nil, err
	}

	for match != nil {
		piece := match.String()

		ids, err := t.bpe(piece)
		if err != nil {
			return nil, err
		}

		result = append(result, ids...)

		match, err = t.pattern.FindNextMatch(match)
		if err != nil {
			return nil, err
		}
	}

	return result, nil
}

func (t *Tokenizer) bpe(piece string) ([]int, error) {
	encoded := t.encodeBytes([]byte(piece))

	symbols := make([]string, 0, len(encoded))

	for _, r := range encoded {
		symbols = append(symbols, string(r))
	}

	for len(symbols) > 1 {
		bestRank := int(^uint(0) >> 1)
		bestIndex := -1

		for i := 0; i < len(symbols)-1; i++ {
			key := symbols[i] + " " + symbols[i+1]

			if rank, ok := t.merges[key]; ok && rank < bestRank {
				bestRank = rank
				bestIndex = i
			}
		}

		if bestIndex < 0 {
			break
		}

		merged := symbols[bestIndex] + symbols[bestIndex+1]

		symbols[bestIndex] = merged
		symbols = append(
			symbols[:bestIndex+1],
			symbols[bestIndex+2:]...,
		)
	}

	result := make([]int, 0, len(symbols))

	for _, symbol := range symbols {
		id, ok := t.tokenToID[symbol]
		if !ok {
			return nil, fmt.Errorf("token not found in vocabulary: %q", symbol)
		}

		result = append(result, id)
	}

	return result, nil
}

// Encode converts text into token IDs.
// Special tokens such as <|im_start|> are recognized directly.
func (t *Tokenizer) Encode(text string) ([]int, error) {
	var result []int

	for len(text) > 0 {
		bestIndex := -1
		bestToken := ""

		for _, token := range t.specialList {
			i := strings.Index(text, token)

			if i >= 0 && (bestIndex < 0 || i < bestIndex) {
				bestIndex = i
				bestToken = token
			}
		}

		if bestIndex < 0 {
			ids, err := t.encodePlain(text)
			if err != nil {
				return nil, err
			}
			result = append(result, ids...)
			break
		}

		if bestIndex > 0 {
			ids, err := t.encodePlain(text[:bestIndex])
			if err != nil {
				return nil, err
			}
			result = append(result, ids...)
		}

		result = append(result, t.special[bestToken])
		text = text[bestIndex+len(bestToken):]
	}

	return result, nil
}

// Decode converts token IDs into UTF-8 text.
// Special tokens are omitted from the returned text.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	var output bytes.Buffer

	for _, id := range ids {
		if id < 0 || id >= len(t.vocab) {
			return "", fmt.Errorf("invalid token ID: %d", id)
		}

		if t.specialIDs[id] {
			continue
		}

		for _, r := range t.vocab[id] {
			b, ok := t.byteDecoder[r]
			if !ok {
				return "", fmt.Errorf("unknown byte-level BPE character: %U", r)
			}
			output.WriteByte(b)
		}
	}

	return output.String(), nil
}
