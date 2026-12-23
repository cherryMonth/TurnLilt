# SAPI synthesis to a memory stream. The Python driver passes JSON via stdin.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech

$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
    16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono
)
$speaker = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $speaker.SetOutputToNull()
    $requests = [Console]::In.ReadToEnd() | ConvertFrom-Json
    $voices = @($speaker.GetInstalledVoices() | Where-Object Enabled |
        ForEach-Object { $_.VoiceInfo.Name })
    $required = @($requests | ForEach-Object { $_.parts } |
        ForEach-Object { $_.voice } | Sort-Object -Unique)
    foreach ($name in $required) {
        if ($name -notin $voices) {
            throw "Required local SAPI voice is missing: $name"
        }
    }

    foreach ($request in $requests) {
        $speaker.Rate = [int]$request.rate
        $culture = [Globalization.CultureInfo]::GetCultureInfo($request.culture)
        $prompt = [System.Speech.Synthesis.PromptBuilder]::new($culture)
        foreach ($part in $request.parts) {
            $prompt.StartVoice($part.voice)
            $prompt.AppendText($part.text)
            $prompt.EndVoice()
        }
        $stream = [System.IO.MemoryStream]::new()
        try {
            $speaker.SetOutputToAudioStream($stream, $format)
            $speaker.Speak($prompt)
            [Console]::Out.WriteLine([Convert]::ToBase64String($stream.ToArray()))
        } finally {
            $speaker.SetOutputToNull()
            $stream.Dispose()
        }
    }
} finally {
    $speaker.Dispose()
}
