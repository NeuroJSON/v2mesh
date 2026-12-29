{ SPDX-License-Identifier: GPL-3.0-or-later }
unit i2mcodec;

{ The codecs of JData's _ArrayZipData_: zlib, gzip, lz4 (and lz4hc), base64 / none,
  and jdai's label codecs labelac and slabelac, which siamize writes its label maps
  with by default. Decoding only.

  labelac / slabelac: a port of the decoder in jdai's src/labelac.cpp (Qianqian Fang,
  BSD-3-Clause or GPL-3.0-or-later; third_party/jdai/jdai.hpp), whose header describes
  the stream. Integer arithmetic throughout, so the result is exact.

  Nothing here uses the LCL. }

{$mode objfpc}{$H+}{$R-}{$Q-}

interface

uses
  Classes, SysUtils, Math, zstream;

{ AData decoded by the codec AMethod (an empty name: zlib). AExpected: the decoded
  size when known (lz4 needs it). An exception, with the reason, if it cannot be. }
function I2MDecompress(const AMethod: string; const AData: TBytes; AExpected: Int64): TBytes;

{ _ArrayShuffle_: the bytes back in element order (ASize bytes each) }
procedure I2MUnshuffle(var AData: TBytes; ASize: Integer);

implementation

type
  TU32s = array of LongWord;
  TU64s = array of QWord;

  { the adaptive counts of the contexts met so far, and their quantized tables }
  TLabelModel = class
  private
    FIds: Int64;               { k^3, when small enough to index directly; else 0: hashed }
    FDense: TU32s;             { context id -> its index + 1 }
    FKeys: TU64s;              { (hashed) id + 1, 0 = free }
    FVals: TU32s;
    FMask: QWord;
    procedure Rehash;
  public
    k: LongWord;
    n: Integer;                { contexts met }
    Counts, Freq, Start: TU32s;
    Total, Mark: TU64s;
    Big: TU32s;
    Dirty: array of Boolean;
    Touched: TU32s;
    nTouched: Integer;
    constructor Create(AK: LongWord);
    function Context(l, u, f: LongWord): LongWord;
    procedure Table(c: LongWord);
    procedure Add(c, s: LongWord; APlane: QWord);
    procedure Settle;
  end;

  { a labelac / slabelac stream: its header, its rANS lanes, and the passes }
  TLabelReader = class
  private
    P: PByte;
    N, At: Int64;
    Name: string;
    State: TU64s;
    Lane: Integer;
    procedure Bad(const AWhat: string);
    function Varint: QWord;
    procedure ReadLanes(AMost: QWord);
    procedure Pass(var ASym: TU32s; nx, ny, nz: Int64; AK: LongWord; const ABlock: TU32s; ABits: Integer);
  public
    function Decode(const AData: TBytes): TBytes;
  end;

const
  kM = 1 shl 16;               { the scale of every quantized table }
  kInc = 128;                  { added to a coded symbol's count }
  kVote = 128;                 { a new context's start for each neighbour's label }
  kLimit = 65535;              { a context is halved while its total is above this }
  { jdai takes 65536 labels, keeping the counts of more than 256 sparse; here they are
    dense, so the labels are limited (memory: labels x contexts) }
  kMostLabels = 2048;

{ ------------------------------------------------------------- the model --- }

constructor TLabelModel.Create(AK: LongWord);
begin
  k := AK;
  FIds := Int64(k) * k * k;
  if FIds <= 1 shl 22 then SetLength(FDense, FIds)   { (zeroed) }
  else
  begin
    FIds := 0;
    SetLength(FKeys, 1 shl 14);
    SetLength(FVals, 1 shl 14);
    FMask := (1 shl 14) - 1;
  end;
end;

function HashOf(id: QWord): QWord; inline;
begin
  Result := id * QWord($9E3779B97F4A7C15);
  Result := Result xor (Result shr 32);
end;

procedure TLabelModel.Rehash;
var
  OldK: TU64s;
  OldV: TU32s;
  i: Integer;
  h: QWord;
begin
  OldK := FKeys;
  OldV := FVals;
  FKeys := nil;
  FVals := nil;
  SetLength(FKeys, 2 * Length(OldK));
  SetLength(FVals, 2 * Length(OldK));
  FMask := Length(FKeys) - 1;
  for i := 0 to High(OldK) do
    if OldK[i] <> 0 then
    begin
      h := HashOf(OldK[i]) and FMask;
      while FKeys[h] <> 0 do h := (h + 1) and FMask;
      FKeys[h] := OldK[i];
      FVals[h] := OldV[i];
    end;
end;

function TLabelModel.Context(l, u, f: LongWord): LongWord;
var
  id, h: QWord;
  c, m, i: Integer;
  Row: PLongWord;
begin
  id := (QWord(l) * k + u) * k + f;
  h := 0;
  if FIds > 0 then
  begin
    if FDense[id] <> 0 then Exit(FDense[id] - 1);
  end
  else
  begin
    if 2 * n >= Length(FKeys) then Rehash;
    h := HashOf(id + 1) and FMask;
    while FKeys[h] <> 0 do
    begin
      if FKeys[h] = id + 1 then Exit(FVals[h]);
      h := (h + 1) and FMask;
    end;
  end;
  c := n;
  Inc(n);
  if n > Length(Total) then
  begin
    m := Max(64, 2 * Length(Total));
    SetLength(Counts, Int64(m) * k);
    SetLength(Freq, Int64(m) * k);
    SetLength(Start, Int64(m) * k);
    SetLength(Total, m);
    SetLength(Mark, m);
    SetLength(Big, m);
    SetLength(Dirty, m);
    SetLength(Touched, m);
  end;
  Row := @Counts[Int64(c) * k];
  for i := 0 to Integer(k) - 1 do Row[i] := 1;
  Inc(Row[l], kVote);
  Inc(Row[u], kVote);
  Inc(Row[f], kVote);
  Total[c] := QWord(k) + 3 * kVote;
  Mark[c] := 0;
  Big[c] := 0;
  Dirty[c] := True;
  if FIds > 0 then FDense[id] := c + 1
  else
  begin
    FKeys[h] := id + 1;
    FVals[h] := c;
  end;
  Result := c;
end;

{ context c's quantized table, made again only when its counts changed }
procedure TLabelModel.Table(c: LongWord);
var
  Row, Fr, St: PLongWord;
  s, b: Integer;
  Tot, Sum: QWord;
  Acc: LongWord;
begin
  if not Dirty[c] then Exit;
  Dirty[c] := False;
  Row := @Counts[Int64(c) * k];
  Fr := @Freq[Int64(c) * k];
  St := @Start[Int64(c) * k];
  Tot := Total[c];
  b := 0;
  for s := 1 to Integer(k) - 1 do
    if Row[s] > Row[b] then b := s;
  Sum := 0;
  for s := 0 to Integer(k) - 1 do
  begin
    Fr[s] := 1 + QWord(Row[s]) * (kM - k) div Tot;
    Inc(Sum, Fr[s]);
  end;
  Inc(Fr[b], LongWord(kM - Sum));
  Acc := 0;
  for s := 0 to Integer(k) - 1 do
  begin
    St[s] := Acc;
    Inc(Acc, Fr[s]);
  end;
  Big[c] := b;
end;

procedure TLabelModel.Add(c, s: LongWord; APlane: QWord);
begin
  Inc(Counts[Int64(c) * k + s], kInc);
  Inc(Total[c], kInc);
  if Mark[c] <> APlane then
  begin
    Mark[c] := APlane;
    Touched[nTouched] := c;
    Inc(nTouched);
  end;
end;

{ after a plane: every touched context halved while its total is above the limit }
procedure TLabelModel.Settle;
var
  q, s: Integer;
  c: LongWord;
  Row: PLongWord;
  Tot: QWord;
begin
  for q := 0 to nTouched - 1 do
  begin
    c := Touched[q];
    Dirty[c] := True;
    Row := @Counts[Int64(c) * k];
    while Total[c] > kLimit do
    begin
      Tot := 0;
      for s := 0 to Integer(k) - 1 do
      begin
        Row[s] := (Row[s] + 1) shr 1;
        Inc(Tot, Row[s]);
      end;
      Total[c] := Tot;
    end;
  end;
  nTouched := 0;
end;

{ ------------------------------------------------------------ the stream --- }

procedure TLabelReader.Bad(const AWhat: string);
begin
  raise Exception.Create(Name + ': ' + AWhat);
end;

function TLabelReader.Varint: QWord;
var
  Shift: Integer;
  b: Byte;
begin
  Result := 0;
  Shift := 0;
  while Shift < 64 do
  begin
    if At >= N then Bad('the header ends early');
    b := P[At];
    Inc(At);
    Result := Result or (QWord(b and $7F) shl Shift);
    if b and $80 = 0 then Exit;
    Inc(Shift, 7);
  end;
  Bad('a malformed number in the header');
end;

procedure TLabelReader.ReadLanes(AMost: QWord);
var
  c: QWord;
  i: Integer;
begin
  c := Varint;
  if (c = 0) or (c > AMost) or (QWord(N - At) div 4 < c) then Bad('a malformed lane count');
  SetLength(State, c);
  for i := 0 to High(State) do
  begin
    State[i] := P[At] or (QWord(P[At + 1]) shl 8) or (QWord(P[At + 2]) shl 16) or (QWord(P[At + 3]) shl 24);
    Inc(At, 4);
  end;
  Lane := 0;
end;

{ the symbols of an nx x ny x nz array, in planes x + y + z = t; with ABlock (blocks of
  edge 2^ABits), only the elements of the mixed blocks (symbol AK) }
procedure TLabelReader.Pass(var ASym: TU32s; nx, ny, nz: Int64; AK: LongWord; const ABlock: TU32s; ABits: Integer);
var
  M: TLabelModel;
  Ctx: TU32s;
  Where: array of Int64;
  t, x, y, z, e, Row, Layer, gx, gy, BRow: Int64;
  q, m0: Integer;
  c, s, Slot, l, u, f, Fs, Ss: LongWord;
  Xs: QWord;
  Fr, St: PLongWord;
begin
  Layer := nx * ny;
  gx := ((nx - 1) shr ABits) + 1;
  gy := ((ny - 1) shr ABits) + 1;
  BRow := 0;
  M := TLabelModel.Create(AK);
  try
    { a plane holds at most one element per (y, z), per (x, z) and per (x, y) }
    q := Min(Min(ny * nz, nx * nz), nx * ny);
    SetLength(Ctx, q);
    SetLength(Where, q);
    for t := 0 to nx + ny + nz - 3 do
    begin
      m0 := 0;
      for z := Max(Int64(0), t - (nx - 1) - (ny - 1)) to Min(nz - 1, t) do
        for y := Max(Int64(0), t - z - (nx - 1)) to Min(ny - 1, t - z) do
        begin
          x := t - z - y;
          if ABlock <> nil then
          begin
            BRow := ((z shr ABits) * gy + (y shr ABits)) * gx;
            if ABlock[BRow + (x shr ABits)] <> AK then Continue;
          end;
          Row := (z * ny + y) * nx;
          e := Row + x;
          if x > 0 then l := ASym[e - 1] else l := 0;
          if y > 0 then u := ASym[e - nx] else u := 0;
          if z > 0 then f := ASym[e - Layer] else f := 0;
          c := M.Context(l, u, f);
          M.Table(c);
          Xs := State[Lane];
          Slot := Xs and $FFFF;
          Fr := @M.Freq[Int64(c) * AK];
          St := @M.Start[Int64(c) * AK];
          s := M.Big[c];   { nearly always the one inside a region }
          if (Slot < St[s]) or (Slot - St[s] >= Fr[s]) then
          begin
            s := 0;
            while (s + 1 < AK) and (St[s + 1] <= Slot) do Inc(s);
          end;
          Fs := Fr[s];
          Ss := St[s];
          Xs := QWord(Fs) * (Xs shr 16) + Slot - Ss;
          if Xs < kM then
          begin
            if At + 2 > N then Bad('the data ends early');
            Xs := (Xs shl 16) or P[At] or (QWord(P[At + 1]) shl 8);
            Inc(At, 2);
          end;
          State[Lane] := Xs;
          Inc(Lane);
          if Lane = Length(State) then Lane := 0;
          ASym[e] := s;
          Ctx[m0] := c;
          Where[m0] := e;
          Inc(m0);
        end;
      for q := 0 to m0 - 1 do M.Add(Ctx[q], ASym[Where[q]], QWord(t) + 1);
      M.Settle;
    end;
  finally
    M.Free;
  end;
end;

function TLabelReader.Decode(const AData: TBytes): TBytes;
var
  Version, i, j, es, Bits: Integer;
  nx, ny, nz, Count, K, gx, gy, gz, q, x, y, z: QWord;
  Values: TBytes;
  Sym, Block: TU32s;
  s: LongWord;
begin
  Result := nil;
  Name := 'labelac';
  N := Length(AData);
  if N < 1 then Bad('no data');
  P := @AData[0];
  At := 1;
  Version := P[0];
  if (Version <> 1) and (Version <> 2) then Bad('an unknown version of the stream (' + IntToStr(Version) + ')');
  if Version = 2 then Name := 'slabelac';
  q := Varint;
  nx := Varint;
  ny := Varint;
  Count := Varint;
  K := Varint;
  if ((q <> 1) and (q <> 2) and (q <> 4) and (q <> 8)) or (nx = 0) or (ny = 0) or (nx > QWord(1) shl 31) or (ny > QWord(1) shl 31) or
     (Count > QWord(1) shl 34) or (K > 65536) or ((Count > 0) and (K = 0)) then Bad('a malformed header');
  if (Count > 0) and (Count mod (nx * ny) <> 0) then Bad('a malformed header');
  es := q;
  if QWord(N - At) < K * QWord(es) then Bad('the value table ends early');
  if Count = 0 then Exit;
  SetLength(Values, K * QWord(es));
  Move(P[At], Values[0], Length(Values));
  Inc(At, Length(Values));
  SetLength(Sym, Count);   { (zeroed) }
  if K > 1 then
  begin
    if K > kMostLabels then Bad(Format('%d labels: more than v2m reads (%d)', [K, kMostLabels]));
    nz := Count div (nx * ny);
    if Version = 1 then
    begin
      ReadLanes(Count);
      Pass(Sym, nx, ny, nz, K, nil, 0);
    end
    else
    begin
      q := Varint;
      if q > 6 then Bad('a malformed block size');
      Bits := q;
      gx := ((nx - 1) shr Bits) + 1;
      gy := ((ny - 1) shr Bits) + 1;
      gz := ((nz - 1) shr Bits) + 1;
      SetLength(Block, gx * gy * gz);
      ReadLanes(Count + gx * gy * gz);
      Pass(Block, gx, gy, gz, K + 1, nil, 0);
      { every element of a single-label block is its block's symbol }
      q := 0;
      for z := 0 to nz - 1 do
        for y := 0 to ny - 1 do
          for x := 0 to nx - 1 do
          begin
            s := Block[((z shr Bits) * gy + (y shr Bits)) * gx + (x shr Bits)];
            if s <> K then Sym[q] := s;
            Inc(q);
          end;
      Pass(Sym, nx, ny, nz, K, Block, Bits);
    end;
  end;
  SetLength(Result, Count * QWord(es));
  if es = 1 then
    for q := 0 to Count - 1 do Result[q] := Values[Sym[q]]
  else
    for q := 0 to Count - 1 do
    begin
      i := Sym[q] * LongWord(es);
      for j := 0 to es - 1 do Result[q * QWord(es) + QWord(j)] := Values[i + j];
    end;
end;

function LabelDecode(const AData: TBytes): TBytes;
var
  R: TLabelReader;
begin
  R := TLabelReader.Create;
  try
    Result := R.Decode(AData);
  finally
    R.Free;
  end;
end;

{ ---------------------------------------------------- lz4, zlib and gzip --- }

{ a raw LZ4 block of AExpected bytes }
function Lz4Decode(const AData: TBytes; AExpected: Int64): TBytes;
var
  n, i, o, Len, Dist, k: Int64;

  procedure More;   { a length's further bytes }
  var
    b: Byte;
  begin
    repeat
      if i >= n then raise Exception.Create('lz4: the data ends early');
      b := AData[i];
      Inc(i);
      Inc(Len, b);
    until b <> 255;
  end;

var
  Token: Byte;
begin
  Result := nil;
  if AExpected <= 0 then raise Exception.Create('lz4: the array has no size');
  SetLength(Result, AExpected);
  n := Length(AData);
  i := 0;
  o := 0;
  while i < n do
  begin
    Token := AData[i];
    Inc(i);
    Len := Token shr 4;
    if Len = 15 then More;
    if (i + Len > n) or (o + Len > AExpected) then raise Exception.Create('lz4: corrupt data');
    if Len > 0 then Move(AData[i], Result[o], Len);
    Inc(i, Len);
    Inc(o, Len);
    if i >= n then Break;   { (the last sequence has no match) }
    if i + 2 > n then raise Exception.Create('lz4: the data ends early');
    Dist := AData[i] or (Int64(AData[i + 1]) shl 8);
    Inc(i, 2);
    Len := Token and 15;
    if Len = 15 then More;
    Inc(Len, 4);
    if (Dist = 0) or (Dist > o) or (o + Len > AExpected) then raise Exception.Create('lz4: corrupt data');
    for k := 0 to Len - 1 do Result[o + k] := Result[o + k - Dist];   { (they may overlap) }
    Inc(o, Len);
  end;
  if o <> AExpected then raise Exception.Create('lz4: fewer bytes than the array has');
end;

{ AFrom: where the data start; ARaw: deflate without zlib's header (a gzip member's) }
function InflateFrom(const AData: TBytes; AFrom: Int64; ARaw: Boolean): TBytes;
var
  Src, Dst: TMemoryStream;
  Z: TDecompressionStream;
  Buf: array[0..65535] of Byte;
  n: Integer;
begin
  Result := nil;
  if Length(AData) <= AFrom then Exit;
  Src := TMemoryStream.Create;
  Dst := TMemoryStream.Create;
  Z := nil;
  try
    Src.Write(AData[AFrom], Length(AData) - AFrom);
    Src.Position := 0;
    Z := TDecompressionStream.Create(Src, ARaw);
    repeat
      n := Z.Read(Buf, SizeOf(Buf));
      if n > 0 then Dst.Write(Buf, n);
    until n <= 0;
    SetLength(Result, Dst.Size);
    if Dst.Size > 0 then Move(Dst.Memory^, Result[0], Dst.Size);
  finally
    Z.Free;
    Dst.Free;
    Src.Free;
  end;
end;

function GzipDecode(const AData: TBytes): TBytes;
var
  i, n: Int64;
  Flags: Byte;

  procedure SkipText;
  begin
    while (i < n) and (AData[i] <> 0) do Inc(i);
    Inc(i);
  end;

begin
  n := Length(AData);
  if (n < 18) or (AData[0] <> $1F) or (AData[1] <> $8B) then raise Exception.Create('gzip: not a gzip stream');
  Flags := AData[3];
  i := 10;
  if Flags and 4 <> 0 then i := i + 2 + AData[i] + 256 * Int64(AData[i + 1]);
  if Flags and 8 <> 0 then SkipText;
  if Flags and 16 <> 0 then SkipText;
  if Flags and 2 <> 0 then Inc(i, 2);
  Result := InflateFrom(AData, i, True);
end;

function I2MDecompress(const AMethod: string; const AData: TBytes; AExpected: Int64): TBytes;
var
  m: string;
begin
  m := LowerCase(Trim(AMethod));
  if (m = '') or (m = 'zlib') or (m = 'zlibmt') then Result := InflateFrom(AData, 0, False)
  else if m = 'gzip' then Result := GzipDecode(AData)
  else if (m = 'lz4') or (m = 'lz4hc') then Result := Lz4Decode(AData, AExpected)
  else if (m = 'labelac') or (m = 'slabelac') then Result := LabelDecode(AData)
  else if (m = 'base64') or (m = 'none') or (m = 'identity') then Result := Copy(AData)
  else raise Exception.Create('the array is compressed with ' + AMethod + ', which v2m does not read');
end;

procedure I2MUnshuffle(var AData: TBytes; ASize: Integer);
var
  Src: TBytes;
  n, i: Int64;
  b: Integer;
begin
  if (ASize < 2) or (Length(AData) mod ASize <> 0) then Exit;
  Src := Copy(AData);
  n := Length(AData) div ASize;
  for b := 0 to ASize - 1 do
    for i := 0 to n - 1 do AData[i * ASize + b] := Src[b * n + i];
end;

end.
