cd ~/rgbd-vit/data
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
R="$HOME/rgbd-vit/venv/bin/hf download kronecker0122/transcg --repo-type dataset --local-dir hf"
[ -f transcg/metadata.json ] || { $R transcg-info.zip && unzip -qo hf/transcg-info.zip; }
for n in "$@"; do
[ -f done$n ] && continue
  f=transcg-data-$n.zip
  echo "=== archive $n"
  $R $f && unzip -qo hf/$f && rm hf/$f && touch done$n || echo "FAILED $n"
done
echo "ALL DONE"
