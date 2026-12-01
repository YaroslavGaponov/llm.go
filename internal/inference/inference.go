package inference

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"

	"github.com/YaroslavGaponov/llm.go/internal/gguf"
	"github.com/YaroslavGaponov/llm.go/internal/logger"
	"github.com/YaroslavGaponov/llm.go/internal/tokenizer"
)

const (
	inferF32  uint32 = 0
	inferF16  uint32 = 1
	inferQ4K  uint32 = 12
	inferQ6K  uint32 = 14
	inferBF16 uint32 = 30
)

type Inference struct {
	model *gguf.GGUF

	tensors map[string]gguf.Tensor
	data    map[string][]byte
	vectors map[string][]float32

	hidden       int
	intermediate int
	layers       int
	heads        int
	kvHeads      int
	headDim      int
	vocab        int

	ropeTheta float64
	epsilon   float32

	tokenizer    *tokenizer.Tokenizer
	maxNewTokens int
}

type layerCache struct {
	keys   [][]float32
	values [][]float32
}

func NewInference(model *gguf.GGUF, maxNewTokens int) (*Inference, error) {
	if model == nil {
		return nil, fmt.Errorf("nil GGUF model")
	}

	e := &Inference{
		model:        model,
		tensors:      make(map[string]gguf.Tensor),
		data:         make(map[string][]byte),
		vectors:      make(map[string][]float32),
		ropeTheta:    1000000,
		epsilon:      1e-6,
		maxNewTokens: maxNewTokens,
	}

	for _, t := range model.Tensors {
		e.tensors[t.Name] = t

		data, err := model.TensorData(t.Name)
		if err != nil {
			return nil, err
		}

		e.data[t.Name] = data
	}

	var err error

	e.hidden, err = e.metaInt("qwen2.embedding_length", 2048)
	if err != nil {
		return nil, err
	}

	e.intermediate, err = e.metaInt("qwen2.feed_forward_length", 11008)
	if err != nil {
		return nil, err
	}

	e.layers, err = e.metaInt("qwen2.block_count", 36)
	if err != nil {
		return nil, err
	}

	e.heads, err = e.metaInt("qwen2.attention.head_count", 16)
	if err != nil {
		return nil, err
	}

	e.kvHeads, err = e.metaInt("qwen2.attention.head_count_kv", 2)
	if err != nil {
		return nil, err
	}

	e.ropeTheta = e.metaFloat("qwen2.rope.freq_base", 1000000)
	e.epsilon = float32(e.metaFloat(
		"qwen2.attention.layer_norm_rms_epsilon",
		1e-6,
	))

	if e.hidden <= 0 ||
		e.layers <= 0 ||
		e.heads <= 0 ||
		e.kvHeads <= 0 ||
		e.intermediate <= 0 {
		return nil, fmt.Errorf("invalid model dimensions")
	}

	if e.hidden%e.heads != 0 {
		return nil, fmt.Errorf("hidden size is not divisible by head count")
	}

	if e.heads%e.kvHeads != 0 {
		return nil, fmt.Errorf("head count is not divisible by KV head count")
	}

	e.headDim = e.hidden / e.heads

	embedding, ok := e.tensors["token_embd.weight"]
	if !ok {
		return nil, fmt.Errorf("token_embd.weight not found")
	}

	if len(embedding.Dimensions) < 2 {
		return nil, fmt.Errorf("invalid token_embd.weight dimensions")
	}

	if int(embedding.Dimensions[0]) != e.hidden {
		return nil, fmt.Errorf("embedding dimension mismatch")
	}

	e.vocab = int(embedding.Dimensions[1])

	if err := e.checkRequiredTensors(); err != nil {
		return nil, err
	}

	tokenizer, err := tokenizer.NewTokenizer(model.Metadata)
	if err != nil {
		return nil, fmt.Errorf("initialize tokenizer: %w", err)
	}

	e.tokenizer = tokenizer

	return e, nil
}

func (e *Inference) metaInt(key string, fallback int) (int, error) {
	v, ok := e.model.Metadata[key]
	if !ok {
		return fallback, nil
	}

	switch n := v.(type) {
	case uint32:
		return int(n), nil
	case uint64:
		return int(n), nil
	case int32:
		return int(n), nil
	case int64:
		return int(n), nil
	case int:
		return n, nil
	default:
		return 0, fmt.Errorf("invalid metadata %s: %T", key, v)
	}
}

func (e *Inference) metaFloat(key string, fallback float64) float64 {
	v, ok := e.model.Metadata[key]
	if !ok {
		return fallback
	}

	switch n := v.(type) {
	case float32:
		return float64(n)
	case float64:
		return n
	case uint32:
		return float64(n)
	case uint64:
		return float64(n)
	case int32:
		return float64(n)
	case int64:
		return float64(n)
	default:
		return fallback
	}
}

func (e *Inference) checkRequiredTensors() error {
	required := []string{
		"token_embd.weight",
		"output_norm.weight",
	}

	for i := 0; i < e.layers; i++ {
		p := fmt.Sprintf("blk.%d.", i)

		required = append(required,
			p+"attn_norm.weight",
			p+"attn_q.weight",
			p+"attn_k.weight",
			p+"attn_v.weight",
			p+"attn_output.weight",
			p+"ffn_norm.weight",
			p+"ffn_gate.weight",
			p+"ffn_up.weight",
			p+"ffn_down.weight",
		)
	}

	for _, name := range required {
		if _, ok := e.tensors[name]; !ok {
			return fmt.Errorf("required tensor not found: %s", name)
		}
	}

	if _, ok := e.tensors["output.weight"]; !ok {
		// Qwen can use tied embeddings.
	}

	return nil
}

// NextToken computes the next token using greedy sampling.
//
// tokens must contain token IDs, not text.
// The method recomputes the complete sequence on every call.

type Candidate struct {
	ID    int
	Score float32
}

func topTokens(logits []float32, n int) []Candidate {
	result := make([]Candidate, 0, n)

	for i, score := range logits {
		result = append(result, Candidate{
			ID:    i,
			Score: score,
		})
	}

	sort.Slice(result, func(i, j int) bool {
		return result[i].Score > result[j].Score
	})

	if len(result) > n {
		result = result[:n]
	}

	return result
}

func (e *Inference) NextToken(tokens []int) (int, error) {
	if len(tokens) == 0 {
		return 0, fmt.Errorf("empty input")
	}

	if len(tokens) > 32768 {
		return 0, fmt.Errorf("context length exceeded")
	}

	cache := make([]layerCache, e.layers)

	var logits []float32

	for pos, token := range tokens {
		if token < 0 || token >= e.vocab {
			return 0, fmt.Errorf("invalid token ID: %d", token)
		}

		var err error
		logits, err = e.forward(token, pos, cache)
		if err != nil {
			return 0, fmt.Errorf("position %d: %w", pos, err)
		}
	}

	logger.Log.Debug().Msg("top list for next tokens:")
	for _, c := range topTokens(logits, 10) {
		decoded, _ := e.tokenizer.Decode([]int{c.ID})
		logger.Log.Debug().Msgf("id=%d score=%f text=%q\n", c.ID, c.Score, decoded)
	}

	return argmax(logits), nil
}

func (e *Inference) forward(
	token int,
	position int,
	cache []layerCache,
) ([]float32, error) {

	x, err := e.tensorRow("token_embd.weight", token)
	if err != nil {
		return nil, err
	}

	for layer := 0; layer < e.layers; layer++ {
		p := fmt.Sprintf("blk.%d.", layer)

		// Attention RMSNorm.
		norm, err := e.vector(p + "attn_norm.weight")
		if err != nil {
			return nil, err
		}

		n := rmsNorm(x, norm, e.epsilon)

		q, err := e.matVec(p+"attn_q.weight", n)
		if err != nil {
			return nil, err
		}

		k, err := e.matVec(p+"attn_k.weight", n)
		if err != nil {
			return nil, err
		}

		v, err := e.matVec(p+"attn_v.weight", n)
		if err != nil {
			return nil, err
		}

		if err := e.addBias(p+"attn_q.bias", q); err != nil {
			return nil, err
		}

		if err := e.addBias(p+"attn_k.bias", k); err != nil {
			return nil, err
		}

		if err := e.addBias(p+"attn_v.bias", v); err != nil {
			return nil, err
		}

		applyRoPE(q, position, e.heads, e.headDim, e.ropeTheta)
		applyRoPE(k, position, e.kvHeads, e.headDim, e.ropeTheta)

		cache[layer].keys = append(cache[layer].keys, k)
		cache[layer].values = append(cache[layer].values, v)

		context := attention(
			q,
			cache[layer].keys,
			cache[layer].values,
			e.heads,
			e.kvHeads,
			e.headDim,
		)

		attnOut, err := e.matVec(p+"attn_output.weight", context)
		if err != nil {
			return nil, err
		}

		if err := e.addBias(p+"attn_output.bias", attnOut); err != nil {
			return nil, err
		}

		addInPlace(x, attnOut)

		// Feed-forward network.
		ffnNorm, err := e.vector(p + "ffn_norm.weight")
		if err != nil {
			return nil, err
		}

		n = rmsNorm(x, ffnNorm, e.epsilon)

		gate, err := e.matVec(p+"ffn_gate.weight", n)
		if err != nil {
			return nil, err
		}

		up, err := e.matVec(p+"ffn_up.weight", n)
		if err != nil {
			return nil, err
		}

		if len(gate) != len(up) {
			return nil, fmt.Errorf("FFN gate/up dimension mismatch")
		}

		for i := range gate {
			gate[i] = silu(gate[i]) * up[i]
		}

		down, err := e.matVec(p+"ffn_down.weight", gate)
		if err != nil {
			return nil, err
		}

		addInPlace(x, down)
	}

	outputNorm, err := e.vector("output_norm.weight")
	if err != nil {
		return nil, err
	}

	x = rmsNorm(x, outputNorm, e.epsilon)

	outputName := "output.weight"
	if _, ok := e.tensors[outputName]; !ok {
		outputName = "token_embd.weight"
	}

	return e.matVec(outputName, x)
}

// --------------------------------------------------
// Tensor access
// --------------------------------------------------

func (e *Inference) tensorRow(name string, row int) ([]float32, error) {
	t, ok := e.tensors[name]
	if !ok {
		return nil, fmt.Errorf("tensor not found: %s", name)
	}

	if len(t.Dimensions) < 2 {
		return nil, fmt.Errorf("tensor %s is not a matrix", name)
	}

	rows := int(t.Dimensions[1])
	if row < 0 || row >= rows {
		return nil, fmt.Errorf("row out of range: %s[%d]", name, row)
	}

	n := int(t.Dimensions[0])
	rowBytes, err := tensorRowBytes(n, t.Type)
	if err != nil {
		return nil, err
	}

	data := e.data[name]
	start := row * rowBytes
	end := start + rowBytes

	if end > len(data) {
		return nil, fmt.Errorf("tensor row out of bounds: %s", name)
	}

	return decodeRow(data[start:end], n, t.Type)
}

func (e *Inference) vector(name string) ([]float32, error) {
	if v, ok := e.vectors[name]; ok {
		return v, nil
	}

	t, ok := e.tensors[name]
	if !ok {
		return nil, fmt.Errorf("tensor not found: %s", name)
	}

	count := 1
	for _, d := range t.Dimensions {
		if d > uint64(gguf.MaxInt()) || count > gguf.MaxInt()/int(d) {
			return nil, fmt.Errorf("tensor too large: %s", name)
		}
		count *= int(d)
	}

	v, err := decodeRow(e.data[name], count, t.Type)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}

	e.vectors[name] = v
	return v, nil
}

func (e *Inference) addBias(name string, dst []float32) error {
	if _, ok := e.tensors[name]; !ok {
		return nil
	}

	bias, err := e.vector(name)
	if err != nil {
		return err
	}

	if len(bias) != len(dst) {
		return fmt.Errorf("bias dimension mismatch: %s", name)
	}

	addInPlace(dst, bias)
	return nil
}

func tensorRowBytes(n int, typ uint32) (int, error) {
	switch typ {
	case inferF32:
		return n * 4, nil
	case inferF16, inferBF16:
		return n * 2, nil
	case inferQ4K:
		if n%256 != 0 {
			return 0, fmt.Errorf("Q4_K row size must be divisible by 256")
		}
		return n / 256 * 144, nil
	case inferQ6K:
		if n%256 != 0 {
			return 0, fmt.Errorf("Q6_K row size must be divisible by 256")
		}
		return n / 256 * 210, nil
	default:
		return 0, fmt.Errorf("unsupported tensor type: %d", typ)
	}
}

func decodeRow(data []byte, count int, typ uint32) ([]float32, error) {
	switch typ {
	case inferF32:
		if len(data) != count*4 {
			return nil, fmt.Errorf("invalid F32 data size")
		}

		out := make([]float32, count)
		for i := range out {
			out[i] = math.Float32frombits(
				binary.LittleEndian.Uint32(data[i*4:]),
			)
		}
		return out, nil

	case inferF16:
		if len(data) != count*2 {
			return nil, fmt.Errorf("invalid F16 data size")
		}

		out := make([]float32, count)
		for i := range out {
			out[i] = gguf.HalfToFloat32(
				binary.LittleEndian.Uint16(data[i*2:]),
			)
		}
		return out, nil

	case inferBF16:
		if len(data) != count*2 {
			return nil, fmt.Errorf("invalid BF16 data size")
		}

		out := make([]float32, count)
		for i := range out {
			v := binary.LittleEndian.Uint16(data[i*2:])
			out[i] = math.Float32frombits(uint32(v) << 16)
		}
		return out, nil

	case inferQ4K:
		return gguf.DecodeQ4_K(data, uint64(count))

	case inferQ6K:
		return decodeQ6_K(data, uint64(count))

	default:
		return nil, fmt.Errorf("unsupported tensor type: %d", typ)
	}
}

// matVec calculates y = W*x.
// GGUF matrix dimensions are [input, output].
func (e *Inference) matVec(name string, x []float32) ([]float32, error) {
	t, ok := e.tensors[name]
	if !ok {
		return nil, fmt.Errorf("tensor not found: %s", name)
	}

	if len(t.Dimensions) < 2 {
		return nil, fmt.Errorf("invalid matrix: %s", name)
	}

	input := int(t.Dimensions[0])
	output := int(t.Dimensions[1])

	if len(x) != input {
		return nil, fmt.Errorf(
			"matVec %s: input size %d, expected %d",
			name, len(x), input,
		)
	}

	rowBytes, err := tensorRowBytes(input, t.Type)
	if err != nil {
		return nil, err
	}

	data := e.data[name]
	if len(data) < output*rowBytes {
		return nil, fmt.Errorf("invalid matrix data size: %s", name)
	}

	y := make([]float32, output)

	for row := 0; row < output; row++ {
		start := row * rowBytes
		y[row] = dotRow(
			data[start:start+rowBytes],
			x,
			t.Type,
		)
	}

	return y, nil
}

// --------------------------------------------------
// Quantized matrix multiplication
// --------------------------------------------------

func dotRow(data []byte, x []float32, typ uint32) float32 {
	var sum float32

	switch typ {
	case inferF32:
		for i, v := range x {
			w := math.Float32frombits(
				binary.LittleEndian.Uint32(data[i*4:]),
			)
			sum += w * v
		}

	case inferF16:
		for i, v := range x {
			w := gguf.HalfToFloat32(
				binary.LittleEndian.Uint16(data[i*2:]),
			)
			sum += w * v
		}

	case inferBF16:
		for i, v := range x {
			w := math.Float32frombits(
				uint32(binary.LittleEndian.Uint16(data[i*2:])) << 16,
			)
			sum += w * v
		}

	case inferQ4K:
		for offset := 0; offset < len(data); offset += 144 {
			sum += dotQ4K(data[offset:offset+144], x[offset/144*256:])
		}

	case inferQ6K:
		for offset := 0; offset < len(data); offset += 210 {
			sum += dotQ6K(data[offset:offset+210], x[offset/210*256:])
		}
	}

	return sum
}

func getScaleMinK4(scales []byte, j int) (uint8, uint8) {
	if j < 4 {
		return scales[j] & 63, scales[j+4] & 63
	}

	d := (scales[j+4] & 0x0f) |
		((scales[j-4] >> 6) << 4)

	m := (scales[j+4] >> 4) |
		((scales[j] >> 6) << 4)

	return d, m
}

func dotQ4K(block []byte, x []float32) float32 {
	d := gguf.HalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
	dmin := gguf.HalfToFloat32(binary.LittleEndian.Uint16(block[2:4]))

	scales := block[4:16]
	qs := block[16:144]

	var sum float32

	for j := 0; j < 256; j += 64 {
		for l := 0; l < 2; l++ {
			scale, min := getScaleMinK4(scales, j/32+l)

			d1 := d * float32(scale)
			m1 := dmin * float32(min)

			for k := 0; k < 32; k++ {
				q := qs[j/2+k]

				var value uint8
				if l == 0 {
					value = q & 0x0f
				} else {
					value = q >> 4
				}

				sum += x[j+l*32+k] *
					(d1*float32(value) - m1)
			}
		}
	}

	return sum
}

func dotQ6K(block []byte, x []float32) float32 {
	ql := block[0:128]
	qh := block[128:192]
	scales := block[192:208]

	d := gguf.HalfToFloat32(binary.LittleEndian.Uint16(block[208:210]))

	var sum float32

	for n := 0; n < 256; n += 128 {
		qlOffset := (n / 128) * 64
		qhOffset := (n / 128) * 32
		scaleOffset := (n / 128) * 8

		for l := 0; l < 32; l++ {
			lo := ql[qlOffset+l]
			hi := ql[qlOffset+l+32]
			h := qh[qhOffset+l]

			q1 := int32(lo&0x0f) | int32(h&0x03)<<4
			q2 := int32(hi&0x0f) | int32((h>>2)&0x03)<<4
			q3 := int32(lo>>4) | int32((h>>4)&0x03)<<4
			q4 := int32(hi>>4) | int32((h>>6)&0x03)<<4

			s0 := float32(int8(scales[scaleOffset+l/16+0]))
			s1 := float32(int8(scales[scaleOffset+l/16+2]))
			s2 := float32(int8(scales[scaleOffset+l/16+4]))
			s3 := float32(int8(scales[scaleOffset+l/16+6]))

			sum += x[n+l] * d * s0 * float32(q1-32)
			sum += x[n+l+32] * d * s1 * float32(q2-32)
			sum += x[n+l+64] * d * s2 * float32(q3-32)
			sum += x[n+l+96] * d * s3 * float32(q4-32)
		}
	}

	return sum
}

func decodeQ6_K(data []byte, count uint64) ([]float32, error) {
	const (
		blockSize  = 256
		blockBytes = 210
	)

	if count == 0 || count%blockSize != 0 {
		return nil, fmt.Errorf("invalid Q6_K element count: %d", count)
	}

	blocks := int(count / blockSize)
	if len(data) != blocks*blockBytes {
		return nil, fmt.Errorf("invalid Q6_K data size")
	}

	out := make([]float32, int(count))

	for b := 0; b < blocks; b++ {
		block := data[b*blockBytes : (b+1)*blockBytes]
		dst := out[b*blockSize : (b+1)*blockSize]

		ql := block[0:128]
		qh := block[128:192]
		scales := block[192:208]
		d := gguf.HalfToFloat32(binary.LittleEndian.Uint16(block[208:210]))

		for n := 0; n < 256; n += 128 {
			qlOffset := (n / 128) * 64
			qhOffset := (n / 128) * 32
			scaleOffset := (n / 128) * 8

			for l := 0; l < 32; l++ {
				lo := ql[qlOffset+l]
				hi := ql[qlOffset+l+32]
				h := qh[qhOffset+l]

				q1 := int32(lo&0x0f) | int32(h&0x03)<<4
				q2 := int32(hi&0x0f) | int32((h>>2)&0x03)<<4
				q3 := int32(lo>>4) | int32((h>>4)&0x03)<<4
				q4 := int32(hi>>4) | int32((h>>6)&0x03)<<4

				s0 := float32(int8(scales[scaleOffset+l/16+0]))
				s1 := float32(int8(scales[scaleOffset+l/16+2]))
				s2 := float32(int8(scales[scaleOffset+l/16+4]))
				s3 := float32(int8(scales[scaleOffset+l/16+6]))

				dst[n+l] = d * s0 * float32(q1-32)
				dst[n+l+32] = d * s1 * float32(q2-32)
				dst[n+l+64] = d * s2 * float32(q3-32)
				dst[n+l+96] = d * s3 * float32(q4-32)
			}
		}
	}

	return out, nil
}

// --------------------------------------------------
// Transformer operations
// --------------------------------------------------

func rmsNorm(x, weight []float32, eps float32) []float32 {
	if len(x) != len(weight) {
		panic("RMSNorm dimension mismatch")
	}

	var sum float32
	for _, v := range x {
		sum += v * v
	}

	scale := float32(1.0 / math.Sqrt(float64(sum/float32(len(x))+eps)))

	out := make([]float32, len(x))
	for i := range x {
		out[i] = x[i] * scale * weight[i]
	}

	return out
}

func applyRoPE(
	x []float32,
	position int,
	heads int,
	headDim int,
	theta float64,
) {
	half := headDim / 2

	for h := 0; h < heads; h++ {
		base := h * headDim

		for i := 0; i < half; i++ {
			freq := 1.0 / math.Pow(
				theta,
				float64(2*i)/float64(headDim),
			)

			angle := float64(position) * freq

			c := float32(math.Cos(angle))
			s := float32(math.Sin(angle))

			a := x[base+i]
			b := x[base+i+half]

			x[base+i] = a*c - b*s
			x[base+i+half] = a*s + b*c
		}
	}
}

func attention(
	q []float32,
	keys [][]float32,
	values [][]float32,
	heads int,
	kvHeads int,
	headDim int,
) []float32 {
	out := make([]float32, heads*headDim)

	groupSize := heads / kvHeads
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	scores := make([]float32, len(keys))

	for h := 0; h < heads; h++ {
		kvHead := h / groupSize
		qOffset := h * headDim
		kvOffset := kvHead * headDim

		var maxScore float32 = -math.MaxFloat32

		for pos := range keys {
			var score float32

			for i := 0; i < headDim; i++ {
				score += q[qOffset+i] * keys[pos][kvOffset+i]
			}

			score *= scale
			scores[pos] = score

			if score > maxScore {
				maxScore = score
			}
		}

		var denominator float32

		for pos := range scores {
			scores[pos] = float32(math.Exp(float64(scores[pos] - maxScore)))
			denominator += scores[pos]
		}

		for pos := range scores {
			scores[pos] /= denominator
		}

		for pos := range values {
			prob := scores[pos]
			for i := 0; i < headDim; i++ {
				out[qOffset+i] += prob * values[pos][kvOffset+i]
			}
		}
	}

	return out
}

func silu(x float32) float32 {
	return x / (1 + float32(math.Exp(float64(-x))))
}

func addInPlace(dst, src []float32) {
	for i := range dst {
		dst[i] += src[i]
	}
}

func argmax(x []float32) int {
	best := 0
	for i := 1; i < len(x); i++ {
		if x[i] > x[best] {
			best = i
		}
	}
	return best
}

// Generate accepts ordinary text and returns generated ordinary text.
// maxNewTokens controls the maximum number of generated tokens.
func (e *Inference) Generate(
	text string,
) (string, error) {
	if e.tokenizer == nil {
		return "", fmt.Errorf("tokenizer is not initialized")
	}

	if e.maxNewTokens <= 0 {
		return "", fmt.Errorf("maxNewTokens must be positive")
	}

	prompt := fmt.Sprintf(
		"<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
		text,
	)
	tokens, err := e.tokenizer.Encode(prompt)
	if err != nil {
		return "", fmt.Errorf("encode prompt: %w", err)
	}

	generated := make([]int, 0, e.maxNewTokens)

	for i := 0; i < e.maxNewTokens; i++ {
		token, err := e.NextToken(tokens)
		if err != nil {
			return "", err
		}
		decoded, err := e.tokenizer.Decode([]int{token})
		if err != nil {
			return "", err
		}

		logger.Log.Debug().Msgf(
			"step=%d token=%d text=%q eos=%d\n",
			i,
			token,
			decoded,
			e.tokenizer.EOSID,
		)

		if token == e.tokenizer.EOSID {
			break
		}

		tokens = append(tokens, token)
		generated = append(generated, token)
	}

	return e.tokenizer.Decode(generated)
}
