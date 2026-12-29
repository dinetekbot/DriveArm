# Shared setup and demo option. Keep src/drive.py arguments intact.
device=${DRIVEARM_DEVICE:-auto}
remaining=()
while (($#)); do
 case "$1" in
  --device) device=${2:?Use --device auto, cpu or cuda}; shift;;
  --device=*) device=${1#*=};;
  *) remaining+=("$1");;
 esac
 shift
done
set -- "${remaining[@]}"
case "$device" in
 auto|cpu|cuda) export DRIVEARM_DEVICE=$device;;
 *) echo "Use --device auto, cpu or cuda." >&2; exit 2;;
esac
