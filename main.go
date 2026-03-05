// depsize takes a go build command and measures the binary size contribution
// of each dependency package.
//
// Usage:
//
//	go run ./cmd/depsize -- env GOOS=wasip1 GOARCH=wasm go build -ldflags="-s -w" -o output.wasm ./path/to/main.go
//
// Or more simply:
//
//	go run ./cmd/depsize -- go build -o mybin ./cmd/myapp
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"text/tabwriter"
)

func main() {
	jsonOutput := flag.Bool("json", false, "output results in JSON format")
	flag.Parse()

	args := flag.Args()

	// Strip leading "--" if present
	if len(args) > 0 && args[0] == "--" {
		args = args[1:]
	}

	if len(args) == 0 {
		fmt.Fprintln(os.Stderr, "Usage: depsize -- [env KEY=VAL ...] go build [flags] <package>")
		os.Exit(1)
	}

	envVars, buildArgs := parseCommand(args)
	goCmd, buildFlags, targetPkg, outputPath := parseBuildArgs(buildArgs)

	if goCmd == "" {
		fmt.Fprintln(os.Stderr, "Error: could not find 'go' command in arguments")
		os.Exit(1)
	}
	if targetPkg == "" {
		fmt.Fprintln(os.Stderr, "Error: could not determine target package from build command")
		os.Exit(1)
	}

	fmt.Fprintf(os.Stderr, "go command:    %s\n", goCmd)
	fmt.Fprintf(os.Stderr, "build flags:   %v\n", buildFlags)
	fmt.Fprintf(os.Stderr, "target pkg:    %s\n", targetPkg)
	fmt.Fprintf(os.Stderr, "output path:   %s\n", outputPath)
	fmt.Fprintf(os.Stderr, "env overrides: %v\n", envVars)
	fmt.Fprintln(os.Stderr)

	// Build the environment for subprocesses
	env := os.Environ()
	env = append(env, envVars...)

	// Collect build flags that affect list (exclude -o and its argument)
	listFlags := filterListFlags(buildFlags)

	// Step 1: Run go list -deps
	fmt.Fprintln(os.Stderr, "Running go list -deps ...")
	deps, err := runGoListDeps(goCmd, listFlags, targetPkg, env)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error running go list -deps: %v\n", err)
		os.Exit(1)
	}

	// Filter packages
	var packages []string
	for _, pkg := range deps {
		pkg = strings.TrimSpace(pkg)
		if pkg == "" || pkg == "command-line-arguments" {
			continue
		}
		// Skip internal/vendor stdlib packages (cannot be imported)
		if isUnimportable(pkg) {
			continue
		}
		packages = append(packages, pkg)
	}

	fmt.Fprintf(os.Stderr, "Found %d importable packages to test\n\n", len(packages))

	// Step 2: Create temp directory for test programs
	tmpDir, err := os.MkdirTemp("", "depsize-*")
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error creating temp dir: %v\n", err)
		os.Exit(1)
	}
	defer os.RemoveAll(tmpDir)

	// Determine output binary path
	outBin := filepath.Join(tmpDir, "test.bin")

	// Get cwd for source files
	cwd, err := os.Getwd()
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error getting cwd: %v\n", err)
		os.Exit(1)
	}

	// Collect build flags, replacing -o with our temp output
	testBuildFlags := replaceOutputFlag(buildFlags, outBin)

	// Step 3: Build baseline (empty program, no imports)
	fmt.Fprintln(os.Stderr, "Building baseline (empty program) ...")
	mainFile := filepath.Join(cwd, "depsize_test_main_0.go")
	defer os.Remove(mainFile)
	baselineSize, err := buildAndMeasure(goCmd, testBuildFlags, mainFile, outBin, env, "")
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error building baseline: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "Baseline size: %d bytes\n\n", baselineSize)

	// Step 4: Test each package in parallel
	type result struct {
		pkg   string
		delta int64
	}
	type workResult struct {
		pkg      string
		delta    int64
		err      error
		internal bool
	}

	numWorkers := runtime.NumCPU()
	jobs := make(chan int, len(packages))
	resultsCh := make(chan workResult, len(packages))

	// Feed jobs
	for i := range packages {
		jobs <- i
	}
	close(jobs)

	// Progress tracking
	var mu sync.Mutex
	completed := 0

	// Start workers
	var wg sync.WaitGroup
	for w := range numWorkers {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			// Each worker gets its own source file and output binary
			wMainFile := filepath.Join(cwd, fmt.Sprintf("depsize_test_main_%d.go", workerID))
			defer os.Remove(wMainFile)
			wOutBin := filepath.Join(tmpDir, fmt.Sprintf("test_%d.bin", workerID))
			wBuildFlags := replaceOutputFlag(buildFlags, wOutBin)

			for i := range jobs {
				pkg := packages[i]

				size, err := buildAndMeasure(goCmd, wBuildFlags, wMainFile, wOutBin, env, pkg)

				mu.Lock()
				completed++
				if err != nil {
					if strings.Contains(err.Error(), "use of internal package") {
						fmt.Fprintf(os.Stderr, "[%d/%d] %s ... skipped (internal)\n", completed, len(packages), pkg)
						mu.Unlock()
						resultsCh <- workResult{pkg: pkg, internal: true}
						continue
					}
					fmt.Fprintf(os.Stderr, "[%d/%d] %s ... FAILED: %v\n", completed, len(packages), pkg, err)
					mu.Unlock()
					resultsCh <- workResult{pkg: pkg, err: err}
					continue
				}

				delta := size - baselineSize
				fmt.Fprintf(os.Stderr, "[%d/%d] %s ... %+d bytes\n", completed, len(packages), pkg, delta)
				mu.Unlock()
				resultsCh <- workResult{pkg: pkg, delta: delta}
			}
		}(w)
	}

	// Close results channel when all workers are done
	go func() {
		wg.Wait()
		close(resultsCh)
	}()

	// Collect results
	var results []result
	var failures []string
	var internals []string
	for r := range resultsCh {
		if r.internal {
			internals = append(internals, r.pkg)
		} else if r.err != nil {
			failures = append(failures, r.pkg)
		} else {
			results = append(results, result{pkg: r.pkg, delta: r.delta})
		}
	}

	// Step 5: Sort by size contribution (descending)
	sort.Slice(results, func(i, j int) bool {
		return results[i].delta > results[j].delta
	})

	// Step 6: Output results to stdout
	if *jsonOutput {
		type jsonEntry struct {
			Package   string `json:"package"`
			SizeDelta int64  `json:"size_delta"`
			Human     string `json:"human"`
		}
		type jsonOutput struct {
			Baseline  int64       `json:"baseline"`
			Packages  []jsonEntry `json:"packages"`
			Internals []string    `json:"internals,omitempty"`
			Failures  []string    `json:"failures,omitempty"`
		}
		out := jsonOutput{
			Baseline:  baselineSize,
			Internals: internals,
			Failures:  failures,
		}
		for _, r := range results {
			out.Packages = append(out.Packages, jsonEntry{
				Package:   r.pkg,
				SizeDelta: r.delta,
				Human:     humanSize(r.delta),
			})
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(out); err != nil {
			fmt.Fprintf(os.Stderr, "Error encoding JSON: %v\n", err)
			os.Exit(1)
		}
	} else {
		fmt.Fprintln(os.Stderr)
		w := tabwriter.NewWriter(os.Stdout, 0, 4, 2, ' ', 0)
		fmt.Fprintf(w, "PACKAGE\tSIZE DELTA\tHUMAN\n")
		fmt.Fprintf(w, "-------\t----------\t-----\n")
		for _, r := range results {
			fmt.Fprintf(w, "%s\t%+d\t%s\n", r.pkg, r.delta, humanSize(r.delta))
		}
		fmt.Fprintf(w, "\n")
		fmt.Fprintf(w, "BASELINE\t%d\t%s\n", baselineSize, humanSize(baselineSize))
		w.Flush()
	}

	// Print internals
	if len(internals) > 0 {
		fmt.Fprintf(os.Stderr, "\n%d packages skipped (internal):\n", len(internals))
		for _, p := range internals {
			fmt.Fprintf(os.Stderr, "  - %s\n", p)
		}
	}

	// Print failures
	if len(failures) > 0 {
		fmt.Fprintf(os.Stderr, "\n%d packages failed to build:\n", len(failures))
		for _, f := range failures {
			fmt.Fprintf(os.Stderr, "  - %s\n", f)
		}
	}
}

// parseCommand separates "env KEY=VAL ... go build ..." into env vars and build args.
func parseCommand(args []string) (envVars []string, buildArgs []string) {
	i := 0
	// Check if the command starts with "env"
	if len(args) > 0 && args[0] == "env" {
		i = 1
		for i < len(args) {
			if strings.Contains(args[i], "=") {
				envVars = append(envVars, args[i])
				i++
			} else {
				break
			}
		}
	}
	buildArgs = args[i:]
	return
}

// parseBuildArgs extracts the go command, build flags, target package, and output path.
func parseBuildArgs(args []string) (goCmd string, buildFlags []string, targetPkg string, outputPath string) {
	if len(args) == 0 {
		return
	}

	goCmd = args[0]
	rest := args[1:]

	// Expect "build" as first arg after go command
	if len(rest) == 0 || rest[0] != "build" {
		return
	}

	// Skip "build"
	rest = rest[1:]

	// Parse remaining args
	for i := 0; i < len(rest); i++ {
		arg := rest[i]
		if arg == "-o" && i+1 < len(rest) {
			outputPath = rest[i+1]
			buildFlags = append(buildFlags, "-o", rest[i+1])
			i++
		} else if after, ok := strings.CutPrefix(arg, "-o="); ok {
			outputPath = after
			buildFlags = append(buildFlags, arg)
		} else if strings.HasPrefix(arg, "-") {
			// Flag with possible value
			if flagTakesValue(arg) {
				if !strings.Contains(arg, "=") && i+1 < len(rest) {
					buildFlags = append(buildFlags, arg, fmt.Sprintf("%q", rest[i+1]))
					i++
				} else {
					flag, value, _ := strings.Cut(arg, "=")
					buildFlags = append(buildFlags, fmt.Sprintf("%s=%q", flag, value))
				}
			} else {
				buildFlags = append(buildFlags, arg)
			}
		} else {
			// This is the target package
			targetPkg = arg
		}
	}

	return
}

// flagTakesValue returns true for go build flags that consume the next argument.
func flagTakesValue(flag string) bool {
	if strings.HasPrefix(flag, "--") {
		flag = flag[1:]
	}
	flagName, _, _ := strings.Cut(flag, "=")
	takesValue := []string{
		"-o", "-p", "-asmflags", "-buildmode", "-buildvcs",
		"-compiler", "-gccgoflags", "-gcflags", "-ldflags",
		"-mod", "-modfile", "-overlay", "-pgo", "-pkgdir",
		"-tags", "-toolexec", "-cover", "-covermode",
	}
	return slices.Contains(takesValue, flagName)
}

// filterListFlags returns build flags suitable for go list (excludes -o).
func filterListFlags(flags []string) []string {
	var out []string
	for i := 0; i < len(flags); i++ {
		if flags[i] == "-o" && i+1 < len(flags) {
			i++ // skip -o and its value
			continue
		}
		if strings.HasPrefix(flags[i], "-o=") {
			continue
		}
		out = append(out, flags[i])
	}
	return out
}

// replaceOutputFlag replaces the -o flag value with the given path,
// or appends -o if not present.
func replaceOutputFlag(flags []string, outPath string) []string {
	var out []string
	replaced := false
	for i := 0; i < len(flags); i++ {
		if flags[i] == "-o" && i+1 < len(flags) {
			out = append(out, "-o", outPath)
			i++
			replaced = true
		} else if strings.HasPrefix(flags[i], "-o=") {
			out = append(out, "-o="+outPath)
			replaced = true
		} else {
			out = append(out, flags[i])
		}
	}
	if !replaced {
		out = append(out, "-o", outPath)
	}
	return out
}

// isUnimportable returns true for packages that cannot be imported with a discard import.
func isUnimportable(pkg string) bool {
	// Standard library internal packages
	if strings.HasPrefix(pkg, "internal/") {
		return true
	}
	// Vendor-prefixed stdlib packages
	if strings.HasPrefix(pkg, "vendor/") {
		return true
	}
	// crypto/internal, etc.
	if strings.Contains(pkg, "/internal/") || strings.Contains(pkg, "/internal") {
		// Only filter stdlib internals (no dots in import path = stdlib)
		if !strings.Contains(pkg, ".") {
			return true
		}
	}
	// Pseudo-packages
	switch pkg {
	case "unsafe", "C", "command-line-arguments":
		return true
	}
	return false
}

// runGoListDeps runs "go list -deps" and returns the list of packages.
func runGoListDeps(goCmd string, flags []string, targetPkg string, env []string) ([]string, error) {
	args := []string{goCmd, "list", "-deps"}
	args = append(args, flags...)
	args = append(args, targetPkg)

	cmd := exec.Command("sh", "-i", "-l", "-c", strings.Join(args, " "))
	cmd.Env = env
	cmd.Stderr = os.Stderr

	out, err := cmd.Output()
	if err != nil {
		fmt.Println(cmd.String())
		return nil, err
	}

	lines := strings.Split(string(out), "\n")
	return lines, nil
}

// buildAndMeasure writes a test program importing the given package (or no import
// if pkg is empty), builds it, and returns the binary size.
// mainFile and outBin must be unique per caller to allow parallel invocation.
func buildAndMeasure(goCmd string, buildFlags []string, mainFile, outBin string, env []string, pkg string) (int64, error) {
	// Write test program
	src := generateTestProgram(pkg)
	if err := os.WriteFile(mainFile, []byte(src), 0o644); err != nil {
		return 0, fmt.Errorf("writing test program: %w", err)
	}

	// Remove old binary
	os.Remove(outBin)

	// Build
	args := []string{goCmd, "build"}
	args = append(args, buildFlags...)
	args = append(args, mainFile)

	cwd, err := os.Getwd()
	if err != nil {
		return 0, fmt.Errorf("getting cwd: %w", err)
	}

	cmd := exec.Command("sh", "-l", "-c", strings.Join(args, " "))
	cmd.Env = env
	cmd.Dir = cwd

	output, err := cmd.CombinedOutput()
	if err != nil {
		return 0, fmt.Errorf("%v: %s", err, string(output))
	}

	// Measure
	info, err := os.Stat(outBin)
	if err != nil {
		return 0, fmt.Errorf("stat output: %w", err)
	}

	return info.Size(), nil
}

// generateTestProgram returns a Go source file that optionally imports a package.
func generateTestProgram(pkg string) string {
	var sb strings.Builder
	sb.WriteString("package main\n\n")
	if pkg != "" {
		fmt.Fprintf(&sb, "import _ %q\n\n", pkg)
	}
	sb.WriteString("func main() {}\n")
	return sb.String()
}

// humanSize formats a byte count into a human-readable string.
func humanSize(b int64) string {
	sign := ""
	if b < 0 {
		sign = "-"
		b = -b
	}

	const (
		KB = 1024
		MB = 1024 * KB
	)

	switch {
	case b >= MB:
		return fmt.Sprintf("%s%.2f MB", sign, float64(b)/float64(MB))
	case b >= KB:
		return fmt.Sprintf("%s%.2f KB", sign, float64(b)/float64(KB))
	default:
		return fmt.Sprintf("%s%d B", sign, b)
	}
}
