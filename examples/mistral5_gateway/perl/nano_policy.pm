package nano_policy;
use strict;
use warnings;
use Encode ();
use JSON::PP ();

# nginx's OK return value is 0. Defining it here (instead of `use nginx`) keeps
# this file exercisable with the system Perl, without the nginx XS extension.
use constant OK => 0;

# Top-level request fields accepted by the loopback Nano service. Keep this in
# sync with the field table in docs/source/tutorials/models/Mistral5.md and the
# launcher's request policy. Request bodies, headers and keys are never logged
# by this module, and error responses only contain the fixed messages below.
my %COMMON_FIELDS = map { $_ => 1 } qw(
    model
    max_tokens
    temperature
    reasoning_effort
    include_reasoning
    stream
    n
    tools
    tool_choice
    response_format
);
my %CHAT_FIELDS = (%COMMON_FIELDS, messages => 1);
my %COMPLETION_FIELDS = (%COMMON_FIELDS, prompt => 1);

sub _fields_for {
    my ($uri) = @_;
    return undef unless defined $uri;
    return \%CHAT_FIELDS if $uri eq '/v1/chat/completions';
    return \%COMPLETION_FIELDS if $uri eq '/v1/completions';
    return undef;
}

# Pure validation entry point; returns (status, fixed_message).
sub validate_body {
    my ($uri, $body) = @_;
    my $allowed = _fields_for($uri);
    return (404, 'Not found') unless defined $allowed;
    return (400, 'Invalid JSON body')
        unless defined($body) && !ref($body) && length($body);
    # Core Encode rejects malformed UTF-8 (including overlongs and encoded
    # surrogates) in linear time; JSON::PP then parses the validated bytes.
    my $ok = eval { Encode::decode('UTF-8', $body, Encode::FB_CROAK | Encode::LEAVE_SRC); 1 };
    return (400, 'Invalid JSON body') unless $ok;
    my $data = eval { JSON::PP->new->utf8->decode($body) };
    return (400, 'Invalid JSON body') if $@ || ref($data) ne 'HASH';
    for my $key (keys %$data) {
        return (400, 'Unsupported request field') unless $allowed->{$key};
    }
    if (exists $data->{n}) {
        my $n = $data->{n};
        return (400, 'Only n=1 is supported')
            unless defined($n) && !ref($n) && $n =~ /\A[0-9]+\z/ && $n == 1;
    }
    return (200, 'ok');
}

sub _reject {
    my ($r, $status, $message) = @_;
    $r->status($status);
    $r->send_http_header('application/json');
    $r->print('{"error":"' . $message . '"}');
    return OK;
}

sub _post {
    my ($r) = @_;
    my ($status, $message) = validate_body($r->uri, $r->request_body);
    return _reject($r, $status, $message) if $status != 200;
    # The body is already buffered in memory; internal redirect to the proxy
    # location that serves the original request URI.
    $r->internal_redirect('/__nano_proxy');
    return OK;
}

sub handle {
    my ($r) = @_;
    return _reject($r, 404, 'Not found') unless $r->request_method eq 'POST';
    return _reject($r, 404, 'Not found') unless _fields_for($r->uri);
    if ($r->has_request_body(\&_post)) {
        return OK;
    }
    return _post($r);
}

1;
