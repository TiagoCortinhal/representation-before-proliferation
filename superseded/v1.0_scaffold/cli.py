import argparse
import sys
from .registries import EncoderRegistry, CohortRegistry
from .core import AnalysisEngine

def main():
    parser = argparse.ArgumentParser(description="Representation analysis pipeline")
    
    parser.add_argument("--encoders", nargs="+", help="Encoder names (from registry)")
    parser.add_argument("--cohort", help="Cohort name (from registry)")
    parser.add_argument("--extract", action="store_true", help="Extract embeddings")
    parser.add_argument("--agreement", action="store_true", help="Compute encoder agreement")
    parser.add_argument("--output", help="Output file")
    parser.add_argument("--list-encoders", action="store_true", help="List available encoders")
    parser.add_argument("--list-cohorts", action="store_true", help="List available cohorts")
    
    args = parser.parse_args()
    
    # List mode
    if args.list_encoders:
        print("Available encoders:")
        for enc in EncoderRegistry.list():
            print(f"  - {enc}")
        return 0
    
    if args.list_cohorts:
        print("Available cohorts:")
        for coh in CohortRegistry.list():
            print(f"  - {coh}")
        return 0
    
    # Require cohort and encoders for analysis
    if not args.cohort or not args.encoders:
        print("Error: --cohort and --encoders required for analysis")
        return 1
    
    # Instantiate cohort
    cohort = CohortRegistry.instantiate(args.cohort)
    print(f"✓ Loaded cohort: {cohort}")
    
    # Process encoders
    encoders = []
    for enc_name in args.encoders:
        try:
            encoder = EncoderRegistry.instantiate(enc_name)
            encoders.append(encoder)
            print(f"✓ Loaded encoder: {encoder}")
        except ValueError as e:
            print(f"✗ {e}")
            return 1
    
    # Extract mode
    if args.extract:
        for encoder in encoders:
            engine = AnalysisEngine(encoder, cohort)
            embeddings = engine.extract_all()
            print(f"✓ Extracted {embeddings.shape[0]} samples, {embeddings.shape[1]} dims")
    
    # Agreement mode
    if args.agreement and len(encoders) > 1:
        engine1 = AnalysisEngine(encoders[0], cohort)
        for encoder2 in encoders[1:]:
            agreement = engine1.compute_agreement(encoder2)
            print(f"Agreement ({encoders[0].name} vs {encoder2.name}): {agreement:.4f}")
    
    print("✓ Done")
    return 0

if __name__ == "__main__":
    sys.exit(main())
